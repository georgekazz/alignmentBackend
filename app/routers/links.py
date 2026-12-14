import io
from collections import defaultdict
from typing import Dict, Iterable, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import JSONResponse, StreamingResponse
from rdflib import BNode, Graph, Literal, URIRef
from rdflib.namespace import OWL, RDF, RDFS, SKOS, XSD
from sqlalchemy import or_
from sqlalchemy.orm import Session, joinedload

from app.access import can_delete_link, get_viewable_project
from app.alignment import link_type_name, link_type_uri, project_files
from app.auth import get_current_user
from app.database import get_db
from app.models import Link, LinkType, Project, User, Vote, utcnow
from app.rdf_utils import label_map, load_parsed_graph
from app.schemas import LinkCreate, LinkResponse, LinkTypeResponse, VoteCreate, VoteRequest, VoteResponse

router = APIRouter(tags=["links"])


# --------------------------------------------------------------------------- serialisation
def link_type_payload(lt: Optional[LinkType]) -> Optional[LinkTypeResponse]:
    if lt is None:
        return None
    out = LinkTypeResponse.model_validate(lt)
    out.name, out.uri = link_type_name(lt), link_type_uri(lt)
    return out


def serialize_links(db: Session, links: Iterable[Link], user: User) -> List[LinkResponse]:
    """Links with readable concept labels and the current user's vote."""
    links = list(links)
    if not links:
        return []
    my_votes = {v.link_id: v.vote for v in db.query(Vote).filter(
        Vote.user_id == user.id, Vote.link_id.in_([l.id for l in links])).all()}

    labels: Dict[str, str] = {}
    by_project: Dict[int, List[Link]] = defaultdict(list)
    for l in links:
        by_project[l.project_id].append(l)
    for pid, plinks in by_project.items():
        uris = [u for l in plinks for u in (l.source_node, l.target_node)]
        project = db.get(Project, pid)
        graphs = []
        if project is not None:
            try:
                graphs = [load_parsed_graph(f, db) for f in project_files(db, project)]
            except HTTPException:
                graphs = []  # files missing: fall back to the URI's local name
        labels.update(label_map(graphs, uris))

    out = []
    for l in links:
        r = LinkResponse.model_validate(l)
        r.source_label, r.target_label = labels.get(l.source_node), labels.get(l.target_node)
        r.my_vote = my_votes.get(l.id, 0)
        r.link_type = link_type_payload(l.link_type)
        out.append(r)
    return out


# --------------------------------------------------------------------------- link types
@router.get("/link-types", response_model=List[LinkTypeResponse])
@router.get("/link-types/", response_model=List[LinkTypeResponse], include_in_schema=False)
def get_link_types(
    group: Optional[str] = Query(None),
    include_private: bool = Query(False),
    db: Session = Depends(get_db),
):
    q = db.query(LinkType)
    if not include_private:
        q = q.filter(LinkType.public.is_(True))
    if group:
        q = q.filter(LinkType.group == group)
    return [link_type_payload(lt) for lt in q.order_by(LinkType.id).all()]


# --------------------------------------------------------------------------- links
@router.post("/links/", response_model=LinkResponse)
def create_link(link: LinkCreate, db: Session = Depends(get_db), current_user: User = Depends(get_current_user)):
    get_viewable_project(db, link.project_id, current_user)
    if not db.get(LinkType, link.link_type_id):
        raise HTTPException(status_code=400, detail="Unknown link type")
    if link.source_node == link.target_node:
        raise HTTPException(status_code=400, detail="A concept cannot be linked to itself")
    existing = db.query(Link).filter(
        Link.project_id == link.project_id,
        Link.source_node == link.source_node,
        Link.target_node == link.target_node,
        Link.link_type_id == link.link_type_id,
    ).first()
    if existing:
        return serialize_links(db, [existing], current_user)[0]
    db_link = Link(
        project_id=link.project_id, user_id=current_user.id,
        source_node=link.source_node, target_node=link.target_node,
        link_type_id=link.link_type_id, suggestion_score=link.suggestion_score,
        upvote=0, downvote=0,
    )
    db.add(db_link)
    db.commit()
    db.refresh(db_link)
    return serialize_links(db, [db_link], current_user)[0]


@router.get("/links", response_model=List[LinkResponse])
@router.get("/user-links/", response_model=List[LinkResponse], include_in_schema=False)
def get_user_links(db: Session = Depends(get_db), current_user: User = Depends(get_current_user)):
    """Links the current user created."""
    links = (db.query(Link).options(joinedload(Link.link_type))
             .filter(Link.user_id == current_user.id).order_by(Link.id.desc()).all())
    return serialize_links(db, links, current_user)


@router.get("/links-vote", response_model=List[LinkResponse])
def get_links_for_voting(db: Session = Depends(get_db), current_user: User = Depends(get_current_user)):
    """Links of the user's own projects and of every shared project."""
    links = (
        db.query(Link)
        .join(Project, Link.project_id == Project.id)
        .options(joinedload(Link.link_type))
        .filter(or_(Project.user_id == current_user.id, Project.public.is_(True)))
        .order_by(Link.id.desc())
        .all()
    )
    return serialize_links(db, links, current_user)


@router.get("/projects/{project_id}/links", response_model=List[LinkResponse])
def list_links(project_id: int, db: Session = Depends(get_db), current_user: User = Depends(get_current_user)):
    get_viewable_project(db, project_id, current_user)
    links = (db.query(Link).options(joinedload(Link.link_type))
             .filter(Link.project_id == project_id).order_by(Link.id.desc()).all())
    return serialize_links(db, links, current_user)


@router.delete("/links/{link_id}")
def delete_link(link_id: int, db: Session = Depends(get_db), current_user: User = Depends(get_current_user)):
    link = db.get(Link, link_id)
    if not link or not can_delete_link(db, link, current_user):
        raise HTTPException(status_code=404, detail="Link not found or you are not allowed to delete it")
    db.query(Vote).filter(Vote.link_id == link_id).delete(synchronize_session=False)
    db.delete(link)
    db.commit()
    return {"message": "Link deleted"}


# --------------------------------------------------------------------------- votes
def apply_vote(db: Session, user: User, link: Link, value: int) -> Optional[Vote]:
    """One vote per user per link. value: 1 = agree, -1 = disagree, 0 = remove."""
    votes = db.query(Vote).filter(Vote.user_id == user.id, Vote.link_id == link.id).all()
    vote = votes[0] if votes else None
    for extra in votes[1:]:  # clean up duplicates left by concurrent requests
        db.delete(extra)
    if value == 0:
        if vote:
            db.delete(vote)
            vote = None
    elif vote:
        vote.vote = value
    else:
        vote = Vote(user_id=user.id, project_id=link.project_id, link_id=link.id, vote=value)
        db.add(vote)
    db.flush()
    values = [v for (v,) in db.query(Vote.vote).filter(Vote.link_id == link.id).all()]
    link.upvote = sum(1 for v in values if v == 1)
    link.downvote = sum(1 for v in values if v == -1)
    db.commit()
    if vote is not None:
        db.refresh(vote)
    return vote


@router.post("/projects/{project_id}/vote", response_model=VoteResponse)
def vote_on_project_link(project_id: int, vote_data: VoteCreate, current_user: User = Depends(get_current_user),
                         db: Session = Depends(get_db)):
    get_viewable_project(db, project_id, current_user)
    link = db.query(Link).filter(Link.id == vote_data.link_id, Link.project_id == project_id).first()
    if not link:
        raise HTTPException(status_code=404, detail="Link not found in this project")
    if vote_data.vote not in (1, -1):
        raise HTTPException(status_code=400, detail="vote must be 1 or -1")
    return apply_vote(db, current_user, link, vote_data.vote)


@router.post("/links/{link_id}/vote")
def vote_on_link(link_id: int, vote: VoteRequest, db: Session = Depends(get_db),
                 current_user: User = Depends(get_current_user)):
    link = db.get(Link, link_id)
    if not link:
        raise HTTPException(status_code=404, detail="Link not found")
    get_viewable_project(db, link.project_id, current_user)
    mapping = {"upvote": 1, "downvote": -1, "remove": 0}
    if vote.type not in mapping:
        raise HTTPException(status_code=400, detail="Invalid vote type (upvote | downvote | remove)")
    apply_vote(db, current_user, link, mapping[vote.type])
    db.refresh(link)
    return {"link_id": link.id, "upvote": link.upvote, "downvote": link.downvote, "my_vote": mapping[vote.type]}


@router.get("/projects/{project_id}/links/{link_id}/score")
def get_link_score(project_id: int, link_id: int, db: Session = Depends(get_db),
                   current_user: User = Depends(get_current_user)):
    get_viewable_project(db, project_id, current_user)
    votes = db.query(Vote).filter(Vote.link_id == link_id).all()
    likes = sum(1 for v in votes if v.vote == 1)
    dislikes = sum(1 for v in votes if v.vote == -1)
    mine = next((v.vote for v in votes if v.user_id == current_user.id), 0)
    return {"link_id": link_id, "score": likes - dislikes, "likes": likes, "dislikes": dislikes, "my_vote": mine}


# --------------------------------------------------------------------------- export
@router.get("/projects/{project_id}/export-links")
def export_project_links_json(project_id: int, db: Session = Depends(get_db),
                              current_user: User = Depends(get_current_user)):
    project = get_viewable_project(db, project_id, current_user)
    links = (db.query(Link).options(joinedload(Link.link_type))
             .filter(Link.project_id == project_id).order_by(Link.id).all())
    if not links:
        raise HTTPException(status_code=404, detail="This project has no links yet")
    data = serialize_links(db, links, current_user)
    payload = {
        "project_id": project_id,
        "project_name": project.name,
        "exported_by": current_user.id,
        "total_links": len(data),
        "export_date": utcnow().isoformat() + "Z",
        "links": [{
            "id": l.id,
            "source_node": l.source_node, "source_label": l.source_label,
            "target_node": l.target_node, "target_label": l.target_label,
            "link_type_id": l.link_type_id,
            "link_type": l.link_type.name if l.link_type else None,
            "predicate": l.link_type.uri if l.link_type else None,
            "suggestion_score": l.suggestion_score,
            "upvote": l.upvote, "downvote": l.downvote,
            "created_at": l.created_at.isoformat() if l.created_at else None,
        } for l in data],
    }
    return JSONResponse(content=payload,
                        headers={"Content-Disposition": f"attachment; filename=project_{project_id}_links.json"})


EXPORT_FORMATS = {
    "turtle": ("text/turtle", "ttl"),
    "xml": ("application/rdf+xml", "rdf"),
    "nt": ("application/n-triples", "nt"),
    "n3": ("text/n3", "n3"),
    "json-ld": ("application/ld+json", "jsonld"),
}
ALIGN = "http://knowledgeweb.semanticweb.org/heterogeneity/alignment#"


@router.get("/projects/{project_id}/export")
def export_project(
    project_id: int,
    format: str = Query("turtle", description="turtle | xml | nt | n3 | json-ld"),
    min_votes: int = Query(-1000, description="Only links with (upvotes - downvotes) >= this value"),
    with_metadata: bool = Query(False, description="Add confidence and votes as reified statements"),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """The project's links as RDF: one triple <source> <predicate> <target> per link."""
    if format not in EXPORT_FORMATS:
        raise HTTPException(status_code=400, detail=f"format must be one of {', '.join(EXPORT_FORMATS)}")
    get_viewable_project(db, project_id, current_user)
    links = (db.query(Link).options(joinedload(Link.link_type))
             .filter(Link.project_id == project_id).order_by(Link.id).all())
    links = [l for l in links if (l.upvote or 0) - (l.downvote or 0) >= min_votes]
    if not links:
        raise HTTPException(status_code=404, detail="No links to export (the project has none, or none pass the vote filter)")

    g = Graph()
    g.bind("skos", SKOS)
    g.bind("owl", OWL)
    g.bind("rdfs", RDFS)
    skipped = 0
    for link in links:
        predicate = link_type_uri(link.link_type) if link.link_type else None
        if not predicate:
            skipped += 1
            continue
        s, p, o = URIRef(link.source_node), URIRef(predicate), URIRef(link.target_node)
        g.add((s, p, o))
        if with_metadata:
            st = BNode()
            g.add((st, RDF.type, RDF.Statement))
            g.add((st, RDF.subject, s))
            g.add((st, RDF.predicate, p))
            g.add((st, RDF.object, o))
            if link.suggestion_score is not None:
                g.add((st, URIRef(ALIGN + "measure"), Literal(round(link.suggestion_score / 100, 3), datatype=XSD.float)))
            g.add((st, URIRef(ALIGN + "upvotes"), Literal(link.upvote or 0, datatype=XSD.integer)))
            g.add((st, URIRef(ALIGN + "downvotes"), Literal(link.downvote or 0, datatype=XSD.integer)))
    if with_metadata:
        g.bind("align", ALIGN)

    media_type, ext = EXPORT_FORMATS[format]
    data = g.serialize(format=format)
    if isinstance(data, str):
        data = data.encode("utf-8")
    headers = {"Content-Disposition": f"attachment; filename=project_{project_id}_alignment.{ext}"}
    if skipped:
        headers["X-Skipped-Links"] = str(skipped)
    return StreamingResponse(io.BytesIO(data), media_type=media_type, headers=headers)
