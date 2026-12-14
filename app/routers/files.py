import os
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, Form, HTTPException, Query, UploadFile
from fastapi import File as UploadFileField
from rdflib import Literal, URIRef
from rdflib.namespace import RDFS, SKOS
from sqlalchemy import or_
from sqlalchemy.orm import Session

from app.access import get_accessible_file, get_owned_file
from app.auth import get_current_user
from app.config import settings
from app.database import get_db
from app import storage
from app.models import File, Project, User
from app.rdf_utils import (
    MAPPING_PROPS, RDF_FORMATS, Hierarchy, forget_graph, get_definition, get_primary_label, load_parsed_graph,
    local_name, node_details_from_graph, parse_source, rdf_format_for, resource_path, safe_filename,
    triples_path_for,
)
from app.schemas import FileResponse, FileUpdate

router = APIRouter(tags=["files"])

_CHUNK = 1024 * 1024


@router.get("/files/", response_model=List[FileResponse])
def list_public_files(db: Session = Depends(get_db)):
    return db.query(File).filter(File.public.is_(True)).order_by(File.id.desc()).all()


@router.get("/my-files", response_model=List[FileResponse])
def get_my_files(current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    """The user's own files and every public file."""
    return (db.query(File)
            .filter(or_(File.owner_id == current_user.id, File.public.is_(True)))
            .order_by(File.id.desc()).all())


@router.get("/files/{file_id}", response_model=FileResponse)
def get_file(file_id: int, db: Session = Depends(get_db), current_user: User = Depends(get_current_user)):
    return get_accessible_file(db, file_id, current_user)


@router.patch("/files/{file_id}", response_model=FileResponse)
def update_file(file_id: int, body: FileUpdate, db: Session = Depends(get_db),
                current_user: User = Depends(get_current_user)):
    file = get_owned_file(db, file_id, current_user)
    if body.public is not None:
        file.public = body.public
    db.commit()
    db.refresh(file)
    return file


@router.post("/files/upload", response_model=FileResponse, status_code=201)
def upload_rdf_file(
    uploaded_file: UploadFile = UploadFileField(...),
    public: bool = Form(False),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    original = safe_filename(uploaded_file.filename)
    if not rdf_format_for(original):
        raise HTTPException(status_code=400, detail=f"Unsupported file type. Supported: {', '.join(RDF_FORMATS)}")

    # received into uploads/tmp, moved to uploads/users/<user>/<file id>/ once the row has an id
    path = storage.new_tmp_path()
    limit = settings.max_upload_mb * 1024 * 1024
    size = 0
    try:
        with open(path, "wb") as out:
            while chunk := uploaded_file.file.read(_CHUNK):
                size += len(chunk)
                if size > limit:
                    raise HTTPException(status_code=413, detail=f"File is larger than {settings.max_upload_mb} MB")
                out.write(chunk)
    except BaseException:
        if os.path.exists(path):
            os.remove(path)
        raise
    if size == 0:
        os.remove(path)
        raise HTTPException(status_code=400, detail="The file is empty")

    db_file = File(
        filename=original,
        resource=storage.relative(path),
        filetype=os.path.splitext(original)[1].lstrip(".").lower(),
        public=public,
        parsed=False,
        status="new",
        owner_id=current_user.id,
    )
    db.add(db_file)
    db.flush()  # assigns the id the folder is named after
    try:
        storage.place_upload(db_file, path, original)
        db.commit()
    except BaseException:
        db.rollback()
        if os.path.exists(path):
            os.remove(path)
        raise
    db.refresh(db_file)
    return db_file


@router.post("/files/{file_id}/parse")
def parse_file(file_id: int, db: Session = Depends(get_db), current_user: User = Depends(get_current_user)):
    """Convert the upload to N-Triples (the form every other endpoint reads)."""
    db_file = get_accessible_file(db, file_id, current_user)
    fmt = rdf_format_for(db_file.filename)
    if not fmt:
        raise HTTPException(status_code=400, detail=f"Unsupported file type. Supported: {', '.join(RDF_FORMATS)}")
    src = resource_path(db_file)
    if not os.path.exists(src):
        raise HTTPException(status_code=404, detail="The uploaded file was not found on the server. Upload it again.")

    def fail(status: int, detail: str):
        db_file.status = "error"
        db.commit()
        raise HTTPException(status_code=status, detail=detail)

    try:
        g = parse_source(src, fmt)
    except Exception as e:  # noqa: BLE001 - rdflib raises many exception types
        fail(422, f"Failed to parse RDF file: {e}")
    if len(g) == 0:
        fail(422, "The file contains no triples. It may be empty or in another format than its extension says.")

    triples_path = triples_path_for(db_file)
    try:
        os.makedirs(os.path.dirname(triples_path), exist_ok=True)
        g.serialize(destination=triples_path, format="nt", encoding="utf-8")
    except Exception as e:  # noqa: BLE001
        fail(500, f"Failed to write triples: {e}")
    forget_graph(triples_path)

    db_file.parsed, db_file.status = True, "parsed"
    db.commit()
    h = Hierarchy(g)
    return {
        "message": "RDF file converted to triples successfully",
        "triples_file": os.path.basename(triples_path),
        "triples_count": len(g),
        "concepts_count": len(h),
        "parsed": True,
        "source_format": fmt,
    }


@router.delete("/files/{file_id}")
def delete_file(file_id: int, db: Session = Depends(get_db), current_user: User = Depends(get_current_user)):
    file = get_owned_file(db, file_id, current_user)
    used = db.query(Project).filter(or_(Project.file1_id == file_id, Project.file2_id == file_id)).count()
    if used:
        raise HTTPException(status_code=409, detail=f"The file is used in {used} project(s). Delete those projects first.")
    forget_graph(triples_path_for(file))
    db.delete(file)
    db.commit()
    storage.remove_file_storage(file)  # its folder; nothing outside UPLOAD_DIR is touched
    return {"message": "File deleted successfully"}


# --------------------------------------------------------------------------- browsing
@router.get("/files/{file_id}/skos")
def get_concept_labels(file_id: int, db: Session = Depends(get_db), current_user: User = Depends(get_current_user)):
    """Every concept with its labels (for the list view of the SKOS viewer)."""
    file = get_accessible_file(db, file_id, current_user)
    g = load_parsed_graph(file, db)
    h = Hierarchy(g)
    rows = []
    for uri in sorted(h.labels, key=h.sort_key):
        node = URIRef(uri)
        labels = [{"value": str(o), "lang": o.language if isinstance(o, Literal) else None}
                  for o in g.objects(node, SKOS.prefLabel)]
        if not labels:
            labels = [{"value": str(o), "lang": o.language if isinstance(o, Literal) else None}
                      for o in g.objects(node, RDFS.label)]
        rows.append({"subject": uri, "label": h.labels[uri], "labels": labels or [{"value": h.labels[uri], "lang": None}]})
    return {"labels": rows, "count": len(rows)}


@router.get("/files/{file_id}/skos-tree")
def get_concept_tree(file_id: int, db: Session = Depends(get_db), current_user: User = Depends(get_current_user)):
    file = get_accessible_file(db, file_id, current_user)
    return Hierarchy(load_parsed_graph(file, db)).tree("label", with_details=True)


@router.get("/node-details-skostree/")
def node_details_in_file(
    uri: str = Query(...),
    file_id: int = Query(...),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> Dict[str, Any]:
    file = get_accessible_file(db, file_id, current_user)
    details = node_details_from_graph(load_parsed_graph(file, db), URIRef(uri))
    if not details:
        raise HTTPException(status_code=404, detail=f"{uri} was not found in {file.filename}")
    return {"uri": uri, "details": details}


@router.get("/files/{file_id}/graph")
def get_file_graph(
    file_id: int,
    root: Optional[str] = Query(None, description="Concept URI to start from; default = top concepts"),
    depth: int = Query(2, ge=1, le=10),
    max_nodes: int = Query(300, ge=10, le=3000),
    include_related: bool = Query(True),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Nodes and edges for the force-directed graph, breadth first from the root(s)."""
    file = get_accessible_file(db, file_id, current_user)
    g = load_parsed_graph(file, db)
    h = Hierarchy(g)
    if not len(h):
        return {"nodes": [], "links": [], "total_concepts": 0, "shown": 0, "truncated": False, "root": root}
    if root:
        if root not in h.labels:
            raise HTTPException(status_code=404, detail="Root concept not found")
        frontier = [root]
    else:
        frontier = h.roots()

    level = {u: 0 for u in frontier[:max_nodes]}
    order = list(level)
    truncated = len(frontier) > max_nodes
    i = 0
    while i < len(order):
        u = order[i]
        i += 1
        if level[u] >= depth:
            continue
        for ch in h.children[u]:
            if ch in level:
                continue
            if len(order) >= max_nodes:
                truncated = True
                break
            level[ch] = level[u] + 1
            order.append(ch)
    included = set(order)
    truncated = truncated or any(
        level[u] < depth and any(ch not in included for ch in h.children[u]) for u in order)

    nodes = [{
        "id": u, "name": h.labels[u], "depth": level[u],
        "children": len(h.children[u]),
        "hidden_children": sum(1 for ch in h.children[u] if ch not in included),
        "has_definition": bool(get_definition(g, URIRef(u))),
    } for u in order]

    links, seen = [], set()

    def add_link(a: str, b: str, rel: str) -> None:
        if a in included and b in included and (a, b, rel) not in seen:
            seen.add((a, b, rel))
            links.append({"source": a, "target": b, "relation": rel})

    for u in order:
        for p in h.parents[u]:
            add_link(u, p, "broader")
        if include_related:
            for r in g.objects(URIRef(u), SKOS.related):
                add_link(u, str(r), "related")
            for prop in MAPPING_PROPS:
                for t in g.objects(URIRef(u), prop):
                    add_link(u, str(t), local_name(str(prop)))

    return {"nodes": nodes, "links": links, "total_concepts": len(h),
            "shown": len(nodes), "truncated": truncated, "root": root,
            "file": {"id": file.id, "filename": file.filename},
            "label": get_primary_label(g, URIRef(root)) if root else None}
