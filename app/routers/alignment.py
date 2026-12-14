import hashlib
import json
import os
from typing import Dict, List, Optional, Tuple

from fastapi import APIRouter, Depends, HTTPException, Query
from rdflib import URIRef
from sqlalchemy.orm import Session

from app import storage
from app.access import get_owned_project, get_viewable_project
from app.alignment import (
    METHODS, build_config, get_matcher, get_embedding_model, mapping_link_types, weights_from_query,
)
from app.auth import get_current_user
from app.config import settings
from app.database import get_db
from app.matcher import DEFAULT_WEIGHTS, RELATIONS, SIGNAL_DESCRIPTIONS, SIGNAL_GROUPS, Matcher
from app.models import Link, Project, User
from app.schemas import AcceptRequest, EvaluateRequest

router = APIRouter(tags=["alignment"])


def suggestions_path(project_id: int, method: str, node_uri: str) -> str:
    h = hashlib.sha1(node_uri.encode("utf-8")).hexdigest()[:12]
    return os.path.join(storage.suggestions_dir(project_id), f"{method}_{h}.json")


def _side(db: Session, project: Project, cfg, uri: str) -> Tuple[Matcher, int]:
    """The matcher read from the side the concept belongs to (1 or 2)."""
    node = URIRef(uri)
    m = get_matcher(db, project, cfg)
    if node in m.idx1.pos:
        return m, 1
    m = m.transposed()
    if node in m.idx1.pos:
        return m, 2
    raise HTTPException(status_code=404, detail="Concept not found in either file (it may have no label)")


@router.get("/match-config")
def match_config():
    return {"weights": DEFAULT_WEIGHTS, "groups": SIGNAL_GROUPS, "descriptions": SIGNAL_DESCRIPTIONS,
            "methods": list(METHODS), "relations": list(RELATIONS), "embedding_model": settings.embedding_model}


@router.post("/match-config/warmup", status_code=202)
def warmup(current_user: User = Depends(get_current_user)):
    """Load the language model now so the first semantic match is not slow."""
    get_embedding_model()
    return {"status": "ready", "embedding_model": settings.embedding_model}


@router.get("/projects/{project_id}/suggestions")
def get_suggestions(
    project_id: int,
    node_uri: str = Query(..., description="URI of the selected concept (from either file)"),
    method: str = Query("hybrid", description="lexical | semantic | hybrid"),
    min_threshold: float = Query(0.4, ge=0.0, le=1.0),
    top_k: int = Query(20, ge=1, le=200),
    use_context: bool = Query(False),
    structural_threshold: float = Query(0.6, ge=0.0, le=1.0),
    propagation_iterations: int = Query(2, ge=0, le=5),
    candidate_floor: float = Query(0.35, ge=0.0, le=1.0),
    weights: Optional[str] = Query(None, description='JSON, e.g. {"label_embedding":0.3}'),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Best matches in the other file for one concept."""
    project = get_viewable_project(db, project_id, current_user)
    cfg = build_config(method, use_context, structural_threshold, propagation_iterations, candidate_floor,
                       weights_from_query(weights))
    m, source_file = _side(db, project, cfg, node_uri)
    result = m.suggestions_for(URIRef(node_uri), min_threshold, top_k)
    result.update({
        "method": method, "source_file": source_file,
        "parameters": {"min_threshold": min_threshold, "top_k": top_k, "structural_threshold": structural_threshold,
                       "propagation_iterations": propagation_iterations, "use_context": use_context,
                       "weights": cfg.weights},
        "summary": m.summary(),
    })
    try:
        path = suggestions_path(project_id, method, node_uri)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False)
    except OSError:
        pass  # the saved copy is a convenience only
    return result


@router.get("/projects/{project_id}/suggestions_full", include_in_schema=False)
def suggestions_full_alias(project_id: int, node_uri: str = Query(...), min_threshold: float = Query(0.4),
                           top_k: int = Query(20), db: Session = Depends(get_db),
                           current_user: User = Depends(get_current_user)):
    return get_suggestions(project_id, node_uri, "lexical", min_threshold, top_k, False, 0.6, 2, 0.35, None,
                           db, current_user)


@router.get("/projects/{project_id}/suggestions_semantic", include_in_schema=False)
def suggestions_semantic_alias(project_id: int, node_uri: str = Query(...), min_threshold: float = Query(0.5),
                               top_k: int = Query(20), use_context: bool = Query(False),
                               db: Session = Depends(get_db), current_user: User = Depends(get_current_user)):
    return get_suggestions(project_id, node_uri, "hybrid", min_threshold, top_k, use_context, 0.6, 2, 0.35, None,
                           db, current_user)


@router.get("/projects/{project_id}/suggestions/read")
def read_suggestions(project_id: int, node_uri: str = Query(...), method: str = Query("hybrid"),
                     db: Session = Depends(get_db), current_user: User = Depends(get_current_user)):
    get_viewable_project(db, project_id, current_user)
    path = suggestions_path(project_id, method, node_uri)
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="No saved suggestions for this concept. Generate them first.")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


@router.get("/projects/{project_id}/compare")
def compare_pair(
    project_id: int,
    source: str = Query(..., description="Concept URI from either file"),
    target: str = Query(..., description="Concept URI from the other file"),
    method: str = Query("hybrid"),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """How the matcher rates one particular pair (used to explain an existing link)."""
    project = get_viewable_project(db, project_id, current_user)
    m, source_file = _side(db, project, build_config(method), source)
    try:
        result = m.compare(URIRef(source), URIRef(target))
    except KeyError:
        raise HTTPException(status_code=404, detail="The target concept is not in the other file of this project")
    result.update({"method": method, "source_file": source_file})
    return result


@router.get("/projects/{project_id}/alignment")
def get_alignment(
    project_id: int,
    method: str = Query("hybrid"),
    min_threshold: float = Query(0.6, ge=0.0, le=1.0),
    use_context: bool = Query(False),
    structural_threshold: float = Query(0.6, ge=0.0, le=1.0),
    propagation_iterations: int = Query(2, ge=0, le=5),
    weights: Optional[str] = Query(None),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """One-to-one alignment of the whole project (Hungarian algorithm over all scores)."""
    project = get_viewable_project(db, project_id, current_user)
    cfg = build_config(method, use_context, structural_threshold, propagation_iterations, 0.35,
                       weights_from_query(weights))
    m = get_matcher(db, project, cfg)
    pairs = m.global_alignment(min_threshold)
    existing = {(l.source_node, l.target_node) for l in db.query(Link).filter(Link.project_id == project_id).all()}
    by_rel: Dict[str, int] = {}
    for p in pairs:
        by_rel[p["suggested_relation"]] = by_rel.get(p["suggested_relation"], 0) + 1
        p["already_linked"] = (p["node1"], p["node2"]) in existing or (p["node2"], p["node1"]) in existing
    return {"project_id": project_id, "method": method, "min_threshold": min_threshold,
            "pairs": pairs, "count": len(pairs), "by_relation": by_rel, "summary": m.summary()}


@router.post("/projects/{project_id}/alignment/evaluate")
def evaluate_alignment(project_id: int, req: EvaluateRequest, db: Session = Depends(get_db),
                       current_user: User = Depends(get_current_user)):
    """Precision / recall / F1 against reference pairs (sent, declared in the data, or the project's links)."""
    project = get_viewable_project(db, project_id, current_user)
    cfg = build_config(req.method, req.use_context, req.structural_threshold, req.propagation_iterations, 0.35,
                       req.weights)
    m = get_matcher(db, project, cfg)
    reference: List[Tuple[str, str]] = [(p[0], p[1]) for p in (req.pairs or []) if len(p) == 2]
    if req.use_existing_mappings:
        reference += [(str(m.idx1.uris[i]), str(m.idx2.uris[j])) for (i, j) in m.existing]
    if req.use_project_links:
        reference += [(l.source_node, l.target_node)
                      for l in db.query(Link).filter(Link.project_id == project_id).all()
                      if (l.upvote or 0) >= (l.downvote or 0)]
    if not reference:
        raise HTTPException(status_code=400,
                            detail="No reference pairs: send pairs, or set use_existing_mappings / use_project_links")
    return {"method": req.method, "weights": cfg.weights, **m.evaluate(reference, req.min_threshold)}


@router.post("/projects/{project_id}/alignment/accept")
def accept_alignment(project_id: int, req: AcceptRequest, db: Session = Depends(get_db),
                     current_user: User = Depends(get_current_user)):
    """Create links for every pair of the 1:1 alignment above min_threshold."""
    project = get_owned_project(db, project_id, current_user)
    cfg = build_config(req.method, req.use_context, req.structural_threshold, req.propagation_iterations, 0.35,
                       req.weights)
    m = get_matcher(db, project, cfg)
    type_for = mapping_link_types(db)
    if not type_for:
        raise HTTPException(status_code=400, detail="No SKOS mapping link types exist (seed the link_types table)")

    existing = {(l.source_node, l.target_node) for l in db.query(Link).filter(Link.project_id == project_id).all()}
    created, already, skipped = 0, 0, []
    for p in m.global_alignment(req.min_threshold):
        rel = p["suggested_relation"]
        if req.relations and rel not in req.relations:
            continue
        lt_id = type_for.get(rel)
        if not lt_id:
            skipped.append({"pair": [p["node1"], p["node2"]], "reason": f"no link type for {rel}"})
            continue
        if (p["node1"], p["node2"]) in existing or (p["node2"], p["node1"]) in existing:
            already += 1
            continue
        db.add(Link(project_id=project_id, user_id=current_user.id, source_node=p["node1"], target_node=p["node2"],
                    link_type_id=lt_id, suggestion_score=round(p["similarity"] * 100, 1), upvote=0, downvote=0))
        existing.add((p["node1"], p["node2"]))
        created += 1
    db.commit()
    return {"created": created, "already_linked": already, "skipped": skipped}
