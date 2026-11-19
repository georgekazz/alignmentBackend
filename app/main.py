import hashlib
import io
import json
import os
import re
import shutil
import unicodedata
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
from fastapi import Depends, FastAPI, Form, HTTPException, Query, UploadFile
from fastapi import File as UploadFileField
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.security import OAuth2PasswordBearer
from jose import JWTError, jwt
from nltk.stem import SnowballStemmer
from pydantic import BaseModel
from rapidfuzz import fuzz
from rdflib import Graph, Literal, URIRef
from rdflib.namespace import OWL, RDF, RDFS, SKOS
from sqlalchemy import or_
from sqlalchemy.orm import Session, aliased, joinedload

from app.auth import ALGORITHM, SECRET_KEY, create_access_token, hash_password, verify_password
from app.database import Base, engine, get_db
from app.models import File, Link, LinkType, Project, User, Vote
from app.schemas import (
    FileCreate,
    FileResponse,
    LinkCreate,
    LinkResponse,
    LinkTypeResponse,
    ProjectResponse,
    VoteCreate,
    VoteRequest,
    VoteResponse,
)

# App / config
Base.metadata.create_all(bind=engine)

app = FastAPI()

origins = [
    "http://127.0.0.1:8000",
    "http://localhost:8000",
    "http://localhost",
    "http://127.0.0.1",
    "http://localhost:5500",
    "http://127.0.0.1:5500",
    "http://192.168.6.123:8000",
    "http://alignment.okfn.gr",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.environ.get("UPLOAD_DIR", os.path.join(BASE_DIR, "uploads"))
TRIPLES_DIR = os.path.join(UPLOAD_DIR, "triples")
SUGGESTIONS_DIR = os.path.join(UPLOAD_DIR, "suggestions")
for _d in (UPLOAD_DIR, TRIPLES_DIR, SUGGESTIONS_DIR):
    os.makedirs(_d, exist_ok=True)

RDF_FORMATS = {
    ".rdf": "xml",
    ".owl": "xml",
    ".xml": "xml",
    ".ttl": "turtle",
    ".n3": "n3",
    ".nt": "nt",
    ".jsonld": "json-ld",
}
PREFERRED_LANG = os.environ.get("PREFERRED_LANG", "el")

EMBEDDING_MODEL_NAME = os.environ.get(
    "EMBEDDING_MODEL", "paraphrase-multilingual-MiniLM-L12-v2"
)


# Auth
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="login")


class UserRegister(BaseModel):
    name: str
    email: str
    password: str


class UserLogin(BaseModel):
    email: str
    password: str


class ProjectCreate(BaseModel):
    name: str
    file1_id: int
    file2_id: int


def get_current_user(token: str = Depends(oauth2_scheme), db: Session = Depends(get_db)) -> User:
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        email: Optional[str] = payload.get("sub")
    except JWTError:
        raise HTTPException(status_code=401, detail="Invalid token")
    if not email:
        raise HTTPException(status_code=401, detail="Invalid token")
    user = db.query(User).filter(User.email == email).first()
    if user is None:
        raise HTTPException(status_code=401, detail="User not found")
    return user


@app.get("/")
def root():
    return {"status": "ok", "docs": "/docs"}


@app.get("/db-test")
def test_db_connection(db: Session = Depends(get_db)):
    try:
        return {"status": "OK", "users_count": db.query(User).count()}
    except Exception as e:  # noqa: BLE001
        return {"status": "ERROR", "details": str(e)}


@app.post("/register")
def register(user: UserRegister, db: Session = Depends(get_db)):
    if db.query(User).filter(User.email == user.email).first():
        raise HTTPException(status_code=400, detail="Email already registered")
    new_user = User(name=user.name, email=user.email, password=hash_password(user.password))
    db.add(new_user)
    db.commit()
    db.refresh(new_user)
    return {"message": "User registered successfully", "user_id": new_user.id}


@app.post("/login")
def login(user: UserLogin, db: Session = Depends(get_db)):
    db_user = db.query(User).filter(User.email == user.email).first()
    if not db_user or not verify_password(user.password, db_user.password):
        raise HTTPException(status_code=401, detail="Invalid credentials")
    token = create_access_token({"sub": db_user.email})
    return {"access_token": token, "token_type": "bearer"}


@app.post("/token")
def login_form(username: str = Form(...), password: str = Form(...), db: Session = Depends(get_db)):
    return login(UserLogin(email=username, password=password), db)


@app.get("/me")
def read_me(current_user: User = Depends(get_current_user)):
    return {
        "id": current_user.id,
        "name": current_user.name,
        "email": current_user.email,
        "created_at": current_user.created_at,
    }


# Shared helpers: files, paths, graphs
def safe_filename(name: str) -> str:
    name = os.path.basename(name or "")
    name = "".join(c for c in name if c.isalnum() or c in ("-", "_", "."))
    return name or "file"


def rdf_format_for(filename: str) -> Optional[str]:
    return RDF_FORMATS.get(os.path.splitext(filename)[1].lower())


def resource_path(file: File) -> str:
    p = file.resource or ""
    if os.path.isabs(p):
        return p
    return os.path.join(BASE_DIR, p)


def triples_path_for(file: File) -> str:
    return os.path.join(TRIPLES_DIR, f"file_{file.id}_triples.nt")


def triples_filename_for(file: File) -> str:
    return os.path.basename(triples_path_for(file))


def user_can_access_file(file: File, user: User) -> bool:
    return bool(file.public) or file.owner_id == user.id


def get_accessible_file(db: Session, file_id: int, user: User) -> File:
    file = db.query(File).filter(File.id == file_id).first()
    if not file or not user_can_access_file(file, user):
        raise HTTPException(status_code=404, detail="File not found")
    return file


def get_owned_project(db: Session, project_id: int, user: User) -> Project:
    project = db.query(Project).filter(Project.id == project_id, Project.user_id == user.id).first()
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    return project


def get_viewable_project(db: Session, project_id: int, user: User) -> Project:
    project = db.query(Project).filter(Project.id == project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    if project.user_id != user.id and not getattr(project, "public", False):
        raise HTTPException(status_code=403, detail="You don't have access to this project")
    return project


_graph_cache: Dict[str, Tuple[float, Graph]] = {}


def load_graph(path: str, fmt: str = "nt") -> Graph:
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail=f"Triples file not found: {os.path.basename(path)}. Re-parse the file.")
    mtime = os.path.getmtime(path)
    cached = _graph_cache.get(path)
    if cached and cached[0] == mtime:
        return cached[1]
    g = Graph()
    g.parse(path, format=fmt)
    _graph_cache[path] = (mtime, g)
    return g


def _legacy_triples_path(file: File) -> str:
    base = os.path.splitext(file.filename)[0]
    base = "".join(c for c in base if c.isalnum() or c in ("-", "_"))
    return os.path.join(TRIPLES_DIR, f"{base}_triples.nt")


def ensure_triples(file: File, db: Session) -> str:
    path = triples_path_for(file)
    if os.path.exists(path):
        return path

    legacy = _legacy_triples_path(file)
    if os.path.exists(legacy):
        os.replace(legacy, path)
        return path

    src = resource_path(file)
    fmt = rdf_format_for(file.filename)
    if not fmt or not os.path.exists(src):
        raise HTTPException(
            status_code=404,
            detail=f"Triples for '{file.filename}' are missing and the original upload could not be found. Upload the file again.",
        )
    g = Graph()
    try:
        g.parse(src, format=fmt)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=422, detail=f"Could not re-parse '{file.filename}': {e}")
    g.serialize(destination=path, format="nt", encoding="utf-8")
    file.parsed = True
    file.status = "parsed"
    db.commit()
    return path


def load_parsed_graph(file: File, db: Session) -> Graph:
    return load_graph(ensure_triples(file, db), "nt")


def load_project_graphs(db: Session, project: Project) -> Tuple[File, Graph, File, Graph]:
    if not project.file1_id or not project.file2_id:
        raise HTTPException(status_code=400, detail="Project must have two files assigned")
    file1 = db.query(File).filter(File.id == project.file1_id).first()
    file2 = db.query(File).filter(File.id == project.file2_id).first()
    if not file1 or not file2:
        raise HTTPException(status_code=404, detail="Project files not found")
    return file1, load_parsed_graph(file1, db), file2, load_parsed_graph(file2, db)


LABEL_PROPS = (SKOS.prefLabel, SKOS.altLabel, RDFS.label)
BROADER_PROPS = (SKOS.broader, RDFS.subClassOf)
NARROWER_PROPS = (SKOS.narrower,)
 
 
def get_all_labels(graph: Graph, uri: URIRef) -> List[str]:
    labels: List[str] = []
    for prop in LABEL_PROPS:
        for label in graph.objects(uri, prop):
            s = str(label).strip()
            if s and s not in labels:
                labels.append(s)
    return labels
 
 
def get_primary_label(graph: Graph, uri: URIRef, lang: str = PREFERRED_LANG) -> Optional[str]:
    fallback: Optional[str] = None
    for prop in LABEL_PROPS:
        for label in graph.objects(uri, prop):
            if isinstance(label, Literal) and label.language == lang:
                return str(label)
            if fallback is None:
                fallback = str(label)
    return fallback
 
 
def get_definition(graph: Graph, uri: URIRef) -> str:
    for prop in (SKOS.definition, SKOS.scopeNote, RDFS.comment):
        v = graph.value(uri, prop)
        if v:
            return str(v)
    return ""
 
 
def get_parents(graph: Graph, uri: URIRef) -> Set[URIRef]:
    parents: Set[URIRef] = set()
    for prop in BROADER_PROPS:
        parents.update(o for o in graph.objects(uri, prop) if isinstance(o, URIRef))
    for prop in NARROWER_PROPS:
        parents.update(s for s in graph.subjects(prop, uri) if isinstance(s, URIRef))
    return parents
 
 
def get_children(graph: Graph, uri: URIRef) -> Set[URIRef]:
    children: Set[URIRef] = set()
    for prop in NARROWER_PROPS:
        children.update(o for o in graph.objects(uri, prop) if isinstance(o, URIRef))
    for prop in BROADER_PROPS:
        children.update(s for s in graph.subjects(prop, uri) if isinstance(s, URIRef))
    return children
 
 
def get_siblings(graph: Graph, uri: URIRef) -> Set[URIRef]:
    siblings: Set[URIRef] = set()
    for parent in get_parents(graph, uri):
        siblings.update(c for c in get_children(graph, parent) if c != uri)
    return siblings
 
 
def local_name(uri: str) -> str:
    return uri.split("#")[-1].split("/")[-1]
 
 
def node_details_from_graph(graph: Graph, uri: URIRef) -> Dict[str, Any]:
    details: Dict[str, List[str]] = {}
    for _, p, o in graph.triples((uri, None, None)):
        details.setdefault(local_name(str(p)), []).append(str(o))
    return {k: (v[0] if len(set(v)) == 1 else sorted(set(v))) for k, v in details.items()}
 
 
# Tree building 
def graph_to_tree(g: Graph) -> Dict[str, Any]:
    if len(g) == 0:
        return {"name": "Root", "uri": "root", "children": []}
 
    names: Dict[str, str] = {}
    for s in set(g.subjects()):
        if not isinstance(s, URIRef):
            continue
        label = get_primary_label(g, s)
        if label and not label.startswith("http"):
            names[str(s)] = label
 
    child_to_parents: Dict[str, Set[str]] = {}
    parent_to_children: Dict[str, List[str]] = {}
 
    def add_edge(child: str, parent: str) -> None:
        if child == parent:
            return
        child_to_parents.setdefault(child, set()).add(parent)
        kids = parent_to_children.setdefault(parent, [])
        if child not in kids:
            kids.append(child)
 
    for s, _, o in g.triples((None, SKOS.broader, None)):
        if isinstance(s, URIRef) and isinstance(o, URIRef):
            add_edge(str(s), str(o))
    for s, _, o in g.triples((None, RDFS.subClassOf, None)):
        if isinstance(s, URIRef) and isinstance(o, URIRef):
            add_edge(str(s), str(o))
    for s, _, o in g.triples((None, SKOS.narrower, None)):
        if isinstance(s, URIRef) and isinstance(o, URIRef):
            add_edge(str(o), str(s))
 
    # parents that appear only as objects still need a name
    for parent in parent_to_children:
        if parent not in names:
            names[parent] = re.sub(r"[_-]", " ", local_name(parent))
 
    # Concept scheme + explicit top concepts
    scheme_uri: Optional[str] = None
    scheme_label: Optional[str] = None
    for s in g.subjects(RDF.type, SKOS.ConceptScheme):
        scheme_uri = str(s)
        scheme_label = get_primary_label(g, s)
        break
 
    top: List[str] = []
    for _, _, o in g.triples((None, SKOS.hasTopConcept, None)):
        if str(o) in names and str(o) not in top:
            top.append(str(o))
    for s, _, _ in g.triples((None, SKOS.topConceptOf, None)):
        if str(s) in names and str(s) not in top:
            top.append(str(s))
 
    if not top:
        top = [u for u in names if not child_to_parents.get(u)]
    if not top:  # everything is in a cycle – take the biggest parents
        top = sorted(names, key=lambda u: len(parent_to_children.get(u, [])), reverse=True)[:20]
 
    def build(uri: str, path: Set[str]) -> Dict[str, Any]:
        node: Dict[str, Any] = {"name": names.get(uri, local_name(uri)), "uri": uri, "children": []}
        if uri in path:
            node["name"] += " (cyclic)"
            return node
        path = path | {uri}
        for child in parent_to_children.get(uri, []):
            if child in names:
                node["children"].append(build(child, path))
        return node
 
    roots = [build(u, set()) for u in top]
 
    root_name, root_uri = "Root", "root"
    if scheme_label:
        root_name, root_uri = scheme_label, scheme_uri or "root"
    elif len(roots) == 1:
        return roots[0]
    return {"name": root_name, "uri": root_uri, "children": roots}
 
 
# Files 
@app.post("/files/", response_model=FileResponse)
def create_file(file: FileCreate, db: Session = Depends(get_db), current_user: User = Depends(get_current_user)):
    data = file.dict()
    data["owner_id"] = current_user.id
    db_file = File(**data)
    db.add(db_file)
    db.commit()
    db.refresh(db_file)
    return db_file
 
 
@app.get("/files/", response_model=List[FileResponse])
def list_files(db: Session = Depends(get_db)):
    return db.query(File).filter(File.public == True).all()  # noqa: E712
 
 
@app.get("/my-files", response_model=List[FileResponse])
def get_my_files(current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    return db.query(File).filter(or_(File.owner_id == current_user.id, File.public == True)).all()  # noqa: E712
 
 
@app.get("/files/{file_id}", response_model=FileResponse)
def get_file(file_id: int, db: Session = Depends(get_db), current_user: User = Depends(get_current_user)):
    return get_accessible_file(db, file_id, current_user)
 
 
@app.post("/files/upload", response_model=FileResponse)
def upload_rdf_file(
    uploaded_file: UploadFile = UploadFileField(...),
    public: bool = Form(False),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    original = safe_filename(uploaded_file.filename)
    fmt = rdf_format_for(original)
    if not fmt:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type. Supported: {', '.join(RDF_FORMATS)}",
        )
 
    # unique on-disk name so two users can upload "thesaurus.rdf"
    disk_name = f"{uuid.uuid4().hex}_{original}"
    file_path = os.path.join(UPLOAD_DIR, disk_name)
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(uploaded_file.file, buffer)
 
    db_file = File(
        filename=original,
        resource=file_path,
        filetype=os.path.splitext(original)[1].lstrip(".").lower(),
        public=public,
        parsed=False,
        status="new",
        owner_id=current_user.id,
    )
    db.add(db_file)
    db.commit()
    db.refresh(db_file)
    return db_file
 
 
@app.post("/files/{file_id}/parse")
def rdf_to_triples(file_id: int, db: Session = Depends(get_db), current_user: User = Depends(get_current_user)):
    db_file = get_accessible_file(db, file_id, current_user)
 
    rdf_format = rdf_format_for(db_file.filename)
    if not rdf_format:
        raise HTTPException(status_code=400, detail=f"Unsupported file type. Supported: {', '.join(RDF_FORMATS)}")
 
    src = resource_path(db_file)
    if not os.path.exists(src):
        raise HTTPException(status_code=404, detail="File resource not found on disk")
 
    g = Graph()
    try:
        g.parse(src, format=rdf_format)
    except Exception as e:  # noqa: BLE001
        db_file.status = "error"
        db.commit()
        raise HTTPException(status_code=422, detail=f"Failed to parse RDF file: {e}")
 
    if len(g) == 0:
        db_file.status = "error"
        db.commit()
        raise HTTPException(status_code=422, detail="Parsed graph is empty. File may be invalid or corrupted.")
 
    triples_path = triples_path_for(db_file)
    try:
        g.serialize(destination=triples_path, format="nt", encoding="utf-8")
    except Exception as e:  # noqa: BLE001
        db_file.status = "error"
        db.commit()
        raise HTTPException(status_code=500, detail=f"Failed to serialize triples: {e}")
 
    _graph_cache.pop(triples_path, None)
    db_file.parsed = True
    db_file.status = "parsed"
    db.commit()
    db.refresh(db_file)
 
    return {
        "message": "RDF file converted to triples successfully",
        "triples_file": os.path.basename(triples_path),
        "triples_count": len(g),
        "parsed": db_file.parsed,
        "source_format": rdf_format,
    }
 
 
@app.delete("/files/{file_id}")
def delete_file(file_id: int, db: Session = Depends(get_db), current_user: User = Depends(get_current_user)):
    file = db.query(File).filter(File.id == file_id, File.owner_id == current_user.id).first()
    if not file:
        raise HTTPException(status_code=404, detail="File not found")
 
    in_use = db.query(Project).filter(or_(Project.file1_id == file_id, Project.file2_id == file_id)).first()
    if in_use:
        raise HTTPException(status_code=400, detail="File is used in a project and cannot be deleted")
 
    for p in (resource_path(file), triples_path_for(file)):
        if os.path.exists(p):
            os.remove(p)
        _graph_cache.pop(p, None)
 
    db.delete(file)
    db.commit()
    return {"message": "File deleted successfully"}
 
 
@app.get("/files/{file_id}/skos")
def get_skos_labels(file_id: int, db: Session = Depends(get_db), current_user: User = Depends(get_current_user)):
    file = get_accessible_file(db, file_id, current_user)
    g = load_parsed_graph(file, db)
    rows = []
    for s in sorted(set(g.subjects(SKOS.prefLabel, None)), key=str):
        if not isinstance(s, URIRef):
            continue
        labels = [{"value": str(o), "lang": o.language if isinstance(o, Literal) else None}
                  for o in g.objects(s, SKOS.prefLabel)]
        rows.append({"subject": str(s), "label": get_primary_label(g, s) or str(s), "labels": labels})
    return {"labels": rows, "count": len(rows)}

@app.get("/files/{file_id}/skos-tree")
def get_skos_tree(file_id: int, db: Session = Depends(get_db), current_user: User = Depends(get_current_user)):
    file = get_accessible_file(db, file_id, current_user)
    g = load_parsed_graph(file, db)

    subjects = set(g.subjects(RDF.type, SKOS.Concept))
    subjects |= set(g.subjects(SKOS.inScheme, None))
    for prop in (SKOS.broader, SKOS.narrower, RDFS.subClassOf):
        for s, _, o in g.triples((None, prop, None)):
            subjects |= {s, o}
    if not subjects:  # nothing hierarchical at all -> anything with a label
        for prop in (SKOS.prefLabel, RDFS.label):
            subjects |= set(g.subjects(prop, None))
    subjects = {s for s in subjects if isinstance(s, URIRef) and (s, RDF.type, SKOS.ConceptScheme) not in g}

    concepts: Dict[str, Dict[str, Any]] = {
        str(s): {"uri": str(s), "label": get_primary_label(g, s) or local_name(str(s)), "parents": [], "children": []}
        for s in subjects
    }

    def add_edge(child: str, parent: str) -> None:
        if child == parent or child not in concepts or parent not in concepts:
            return
        if parent not in concepts[child]["parents"]:
            concepts[child]["parents"].append(parent)
            concepts[parent]["children"].append(child)

    for s, _, o in g.triples((None, SKOS.broader, None)):
        add_edge(str(s), str(o))
    for s, _, o in g.triples((None, RDFS.subClassOf, None)):
        add_edge(str(s), str(o))
    for s, _, o in g.triples((None, SKOS.narrower, None)):
        add_edge(str(o), str(s))

    roots: Set[str] = set()
    for _, _, o in g.triples((None, SKOS.hasTopConcept, None)):
        roots.add(str(o))
    for s, _, _ in g.triples((None, SKOS.topConceptOf, None)):
        roots.add(str(s))
    roots = {r for r in roots if r in concepts}
    if not roots:
        roots = {u for u, c in concepts.items() if not c["parents"]}
    if not roots and concepts:  # everything is in a cycle -> biggest parents
        roots = set(sorted(concepts, key=lambda u: len(concepts[u]["children"]), reverse=True)[:20])

    DETAIL_PROPS = [SKOS.prefLabel, SKOS.altLabel, SKOS.hiddenLabel, SKOS.definition, SKOS.scopeNote,
                    SKOS.example, SKOS.notation, SKOS.related, RDFS.comment]

    def details_for(uri: str) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for p in DETAIL_PROPS:
            values = sorted({str(o) for o in g.objects(URIRef(uri), p)})
            if values:
                out[local_name(str(p))] = values if len(values) > 1 else values[0]
        return out

    def build(uri: str, path: Set[str]) -> Dict[str, Any]:
        c = concepts[uri]
        if uri in path:
            return {"label": c["label"] + " (κυκλική αναφορά)", "uri": uri, "details": {}, "children": []}
        path = path | {uri}
        children = sorted(c["children"], key=lambda u: concepts[u]["label"].lower())
        return {"label": c["label"], "uri": uri, "details": details_for(uri), "children": [build(ch, path) for ch in children]}

    return [build(u, set()) for u in sorted(roots, key=lambda u: concepts[u]["label"].lower())]
 
 
@app.get("/node-details-skostree/")
def node_details_skostree(
    uri: str = Query(...),
    file_id: int = Query(...),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> Dict[str, Any]:
    file = get_accessible_file(db, file_id, current_user)
    g = load_parsed_graph(file, db)
    details = node_details_from_graph(g, URIRef(uri))
    if not details:
        raise HTTPException(status_code=404, detail=f"Node {uri} not found in {file.filename}")
    return {"uri": uri, "details": details}
 
 
# Projects 
@app.get("/my-projects")
def get_my_projects(current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    File1, File2 = aliased(File), aliased(File)
    rows = (
        db.query(
            Project.id,
            Project.name,
            Project.created_at,
            File1.filename.label("file1_name"),
            File2.filename.label("file2_name"),
        )
        .join(File1, Project.file1_id == File1.id, isouter=True)
        .join(File2, Project.file2_id == File2.id, isouter=True)
        .filter(Project.user_id == current_user.id)
        .all()
    )
    return [
        {"id": r.id, "name": r.name, "file1_name": r.file1_name, "file2_name": r.file2_name, "created_at": r.created_at}
        for r in rows
    ]
 
 
@app.get("/projects/{project_id}", response_model=ProjectResponse)
def get_project(project_id: int, db: Session = Depends(get_db), current_user: User = Depends(get_current_user)):
    return get_owned_project(db, project_id, current_user)
 
 
@app.post("/projects/")
def create_project(project: ProjectCreate, db: Session = Depends(get_db), current_user: User = Depends(get_current_user)):
    if project.file1_id == project.file2_id:
        raise HTTPException(status_code=400, detail="Choose two different files")
    file1 = get_accessible_file(db, project.file1_id, current_user)
    file2 = get_accessible_file(db, project.file2_id, current_user)
    if not (file1.parsed and file2.parsed):
        raise HTTPException(status_code=400, detail="Both files must be parsed first")
 
    new_project = Project(name=project.name, user_id=current_user.id, file1_id=file1.id, file2_id=file2.id)
    db.add(new_project)
    db.commit()
    db.refresh(new_project)
    return {"message": "Project created successfully", "project_id": new_project.id, "files": [file1.filename, file2.filename]}
 
 
@app.delete("/projects/{project_id}")
def delete_project(project_id: int, db: Session = Depends(get_db), current_user: User = Depends(get_current_user)):
    project = get_owned_project(db, project_id, current_user)
 
    link_ids = [lid for (lid,) in db.query(Link.id).filter(Link.project_id == project_id).all()]
    votes_deleted = 0
    if link_ids:
        votes_deleted = db.query(Vote).filter(Vote.link_id.in_(link_ids)).delete(synchronize_session=False)
    votes_deleted += db.query(Vote).filter(Vote.project_id == project_id).delete(synchronize_session=False)
    links_deleted = db.query(Link).filter(Link.project_id == project_id).delete(synchronize_session=False)
 
    for fn in os.listdir(SUGGESTIONS_DIR):
        if fn.startswith(f"{project_id}_"):
            os.remove(os.path.join(SUGGESTIONS_DIR, fn))
 
    name = project.name
    db.delete(project)
    db.commit()
    return {
        "message": f"Project '{name}' deleted successfully",
        "deleted_project_id": project_id,
        "deleted_links": links_deleted,
        "deleted_votes": votes_deleted,
    }
 
 
@app.get("/project-files/{project_id}")
def get_project_files(
    project_id: int,
    include_content: bool = Query(False, description="Also return the raw N-Triples text"),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    project = get_viewable_project(db, project_id, current_user)
    file1, g1, file2, g2 = load_project_graphs(db, project)
 
    out = []
    for file, g in ((file1, g1), (file2, g2)):
        entry: Dict[str, Any] = {
            "id": file.id,
            "filename": triples_filename_for(file),
            "original_filename": file.filename,
            "filetype": "nt",
            "status": file.status,
            "public": file.public,
            "created_at": file.created_at,
            "tree": graph_to_tree(g),
            "triples_count": len(g),
        }
        if include_content:
            with open(triples_path_for(file), "r", encoding="utf-8") as f:
                entry["content"] = f.read()
        out.append(entry)
    return out
 
 
@app.get("/node-details/")
def node_details(
    project_id: int = Query(...),
    uri: str = Query(...),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    project = get_viewable_project(db, project_id, current_user)
    _, g1, _, g2 = load_project_graphs(db, project)
    node = URIRef(uri)
    details: Dict[str, Any] = {}
    for g in (g1, g2):
        d = node_details_from_graph(g, node)
        if d:
            details.update(d)
    if not details:
        raise HTTPException(status_code=404, detail=f"Node {uri} not found in project files")
    return {"uri": uri, "details": details}
 
 
# Link types, links, votes 
@app.get("/link-types", response_model=List[LinkTypeResponse])
@app.get("/link-types/", response_model=List[LinkTypeResponse], include_in_schema=False)
def get_link_types(
    group: Optional[str] = Query(None),
    include_private: bool = Query(False),
    db: Session = Depends(get_db),
):
    q = db.query(LinkType)
    if not include_private:
        q = q.filter(LinkType.public == True)  # noqa: E712
    if group:
        q = q.filter(LinkType.group == group)
    return q.all()
 
 
@app.post("/links/", response_model=LinkResponse)
def create_link(link: LinkCreate, db: Session = Depends(get_db), current_user: User = Depends(get_current_user)):
    get_viewable_project(db, link.project_id, current_user)
    if not db.query(LinkType).filter(LinkType.id == link.link_type_id).first():
        raise HTTPException(status_code=400, detail="Unknown link type")
 
    existing = (
        db.query(Link)
        .filter(
            Link.project_id == link.project_id,
            Link.source_node == link.source_node,
            Link.target_node == link.target_node,
            Link.link_type_id == link.link_type_id,
        )
        .first()
    )
    if existing:
        return existing
 
    db_link = Link(
        project_id=link.project_id,
        user_id=current_user.id,
        source_node=link.source_node,
        target_node=link.target_node,
        link_type_id=link.link_type_id,
        suggestion_score=link.suggestion_score,
        upvote=0,
        downvote=0,
    )
    db.add(db_link)
    db.commit()
    db.refresh(db_link)
    return db_link
 
 
@app.get("/links", response_model=List[LinkResponse])
@app.get("/user-links/", response_model=List[LinkResponse], include_in_schema=False)
def get_user_links(db: Session = Depends(get_db), current_user: User = Depends(get_current_user)):
    return db.query(Link).filter(Link.user_id == current_user.id).all()
 
 
@app.get("/links-vote", response_model=List[LinkResponse])
def get_links_for_voting(db: Session = Depends(get_db), current_user: User = Depends(get_current_user)):
    """All links of public projects (plus the user's own) with their link type."""
    return (
        db.query(Link)
        .join(Project, Link.project_id == Project.id)
        .options(joinedload(Link.link_type))
        .filter(or_(Project.user_id == current_user.id, getattr(Project, "public", False) == True))  # noqa: E712
        .all()
    )
 
 
@app.get("/projects/{project_id}/links", response_model=List[LinkResponse])
def list_links(project_id: int, db: Session = Depends(get_db), current_user: User = Depends(get_current_user)):
    get_viewable_project(db, project_id, current_user)
    return db.query(Link).options(joinedload(Link.link_type)).filter(Link.project_id == project_id).all()
 
 
@app.delete("/links/{link_id}")
def delete_link(link_id: int, db: Session = Depends(get_db), current_user: User = Depends(get_current_user)):
    link = db.query(Link).filter(Link.id == link_id, Link.user_id == current_user.id).first()
    if not link:
        raise HTTPException(status_code=404, detail="Link not found or you don't have permission")
    db.query(Vote).filter(Vote.link_id == link_id).delete(synchronize_session=False)
    db.delete(link)
    db.commit()
    return {"message": "Link deleted"}
 
 
def apply_vote(db: Session, user: User, link: Link, value: int) -> Vote:
    """One vote per user per link. value: 1 = like, -1 = dislike, 0 = remove."""
    vote = db.query(Vote).filter(Vote.user_id == user.id, Vote.link_id == link.id).first()
    if value == 0:
        if vote:
            db.delete(vote)
    elif vote:
        vote.vote = value
    else:
        vote = Vote(user_id=user.id, project_id=link.project_id, link_id=link.id, vote=value)
        db.add(vote)
    db.flush()
 
    votes = db.query(Vote).filter(Vote.link_id == link.id).all()
    link.upvote = sum(1 for v in votes if v.vote == 1)
    link.downvote = sum(1 for v in votes if v.vote == -1)
    db.commit()
    if vote is not None and value != 0:
        db.refresh(vote)
    return vote
 
 
@app.post("/projects/{project_id}/vote", response_model=VoteResponse)
def vote_on_project_link(
    project_id: int,
    vote_data: VoteCreate,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    get_viewable_project(db, project_id, current_user)
    link = db.query(Link).filter(Link.id == vote_data.link_id, Link.project_id == project_id).first()
    if not link:
        raise HTTPException(status_code=404, detail="Link not found in this project")
    if vote_data.vote not in (1, -1):
        raise HTTPException(status_code=400, detail="vote must be 1 or -1")
    return apply_vote(db, current_user, link, vote_data.vote)
 
 
@app.post("/links/{link_id}/vote")
def vote_on_link(
    link_id: int,
    vote: VoteRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    link = db.query(Link).filter(Link.id == link_id).first()
    if not link:
        raise HTTPException(status_code=404, detail="Link not found")
    get_viewable_project(db, link.project_id, current_user)
 
    mapping = {"upvote": 1, "downvote": -1, "remove": 0}
    if vote.type not in mapping:
        raise HTTPException(status_code=400, detail="Invalid vote type (upvote | downvote | remove)")
    apply_vote(db, current_user, link, mapping[vote.type])
    db.refresh(link)
    return {"link_id": link.id, "upvote": link.upvote, "downvote": link.downvote}
 
 
@app.get("/projects/{project_id}/links/{link_id}/score")
def get_link_score(project_id: int, link_id: int, db: Session = Depends(get_db), current_user: User = Depends(get_current_user)):
    get_viewable_project(db, project_id, current_user)
    votes = db.query(Vote).filter(Vote.link_id == link_id).all()
    likes = sum(1 for v in votes if v.vote == 1)
    dislikes = sum(1 for v in votes if v.vote == -1)
    mine = next((v.vote for v in votes if v.user_id == current_user.id), 0)
    return {"link_id": link_id, "score": likes - dislikes, "likes": likes, "dislikes": dislikes, "my_vote": mine}
 
 
# Export 
@app.get("/projects/{project_id}/export-links")
def export_project_links_json(project_id: int, db: Session = Depends(get_db), current_user: User = Depends(get_current_user)):
    project = get_owned_project(db, project_id, current_user)
    links = db.query(Link).options(joinedload(Link.link_type)).filter(Link.project_id == project_id).all()
    if not links:
        raise HTTPException(status_code=404, detail="No links found for this project")
 
    links_data = [
        {
            "id": l.id,
            "source_node": l.source_node,
            "target_node": l.target_node,
            "link_type_id": l.link_type_id,
            "link_type": getattr(l.link_type, "inner", None),
            "suggestion_score": l.suggestion_score,
            "upvote": l.upvote,
            "downvote": l.downvote,
            "created_at": l.created_at.isoformat() if l.created_at else None,
        }
        for l in links
    ]
    return JSONResponse(
        content={
            "project_id": project_id,
            "project_name": project.name,
            "user_id": current_user.id,
            "total_links": len(links),
            "export_date": datetime.now().isoformat(),
            "links": links_data,
        },
        headers={"Content-Disposition": f"attachment; filename=project_{project_id}_links.json"},
    )
 
 
EXPORT_FORMATS = {
    "turtle": ("text/turtle", "ttl"),
    "xml": ("application/rdf+xml", "rdf"),
    "nt": ("application/n-triples", "nt"),
    "n3": ("text/n3", "n3"),
    "json-ld": ("application/ld+json", "jsonld"),
}
 
 
@app.get("/projects/{project_id}/export")
def export_project(
    project_id: int,
    format: str = Query("turtle", description="turtle | xml | nt | n3 | json-ld"),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    get_owned_project(db, project_id, current_user)
    links = db.query(Link).filter(Link.project_id == project_id).all()
    if not links:
        raise HTTPException(status_code=404, detail="No links found for this project")
 
    link_type_map = {lt.id: link_type_uri(lt) for lt in db.query(LinkType).all()}
    g = Graph()
    g.bind("skos", SKOS)
    g.bind("owl", OWL)
    for link in links:
        predicate = link_type_map.get(link.link_type_id)
        if predicate:
            g.add((URIRef(link.source_node), URIRef(predicate), URIRef(link.target_node)))
 
    fmt = format if format in EXPORT_FORMATS else "turtle"
    media_type, ext = EXPORT_FORMATS[fmt]
    data = g.serialize(format=fmt)
    if isinstance(data, str):
        data = data.encode("utf-8")
    return StreamingResponse(
        io.BytesIO(data),
        media_type=media_type,
        headers={"Content-Disposition": f"attachment; filename=project_{project_id}_alignment.{ext}"},
    )
 
 
import threading
from collections import OrderedDict
 
from app.matcher import DEFAULT_WEIGHTS, MatchConfig, Matcher, MatchTooLarge, SIGNAL_GROUPS
 
_embedding_model = None
_matchers: "OrderedDict[tuple, Matcher]" = OrderedDict()
_matchers_lock = threading.Lock()
MATCHER_CACHE_SIZE = 6
 
 
def get_embedding_model():
    global _embedding_model
    if _embedding_model is None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as e:  # pragma: no cover
            raise HTTPException(status_code=503, detail=f"sentence-transformers not installed: {e}")
        print(f"Loading embedding model: {EMBEDDING_MODEL_NAME}")
        _embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    return _embedding_model
 
 
def parse_weights(weights: Optional[str]) -> Dict[str, float]:
    """weights query param: JSON object {"signal": weight}. Unknown keys rejected."""
    w = dict(DEFAULT_WEIGHTS)
    if not weights:
        return w
    try:
        user = json.loads(weights)
    except json.JSONDecodeError:
        raise HTTPException(status_code=400, detail="weights must be a JSON object")
    bad = set(user) - set(w)
    if bad:
        raise HTTPException(status_code=400, detail=f"Unknown signals: {sorted(bad)}. Known: {sorted(w)}")
    for k, v in user.items():
        w[k] = float(v)
    return w
 
 
def build_config(method: str, use_context: bool, structural_threshold: float, propagation_iterations: int,
                 candidate_floor: float, weights: Optional[str]) -> MatchConfig:
    if method not in ("lexical", "semantic", "hybrid"):
        raise HTTPException(status_code=400, detail="method must be lexical, semantic or hybrid")
    return MatchConfig(
        method=method,
        weights=parse_weights(weights),
        candidate_floor=candidate_floor,
        structural_threshold=structural_threshold,
        propagation_iterations=propagation_iterations,
        use_context=use_context,
        preferred_lang=PREFERRED_LANG,
    )
 
_matcher_build_locks: Dict[tuple, threading.Lock] = {}

def get_matcher(db: Session, project: Project, cfg: MatchConfig, reverse: bool = False) -> Matcher:
    
    file1, g1, file2, g2 = load_project_graphs(db, project)
    key = (
        project.id,
        os.path.getmtime(triples_path_for(file1)), os.path.getmtime(triples_path_for(file2)),
        cfg.method, cfg.use_context, cfg.structural_threshold, cfg.propagation_iterations, cfg.candidate_floor,
        tuple(sorted(cfg.weights.items())),
    )
    with _matchers_lock:
        m = _matchers.get(key)
        if m is not None:
            _matchers.move_to_end(key)
        else:
            build_lock = _matcher_build_locks.setdefault(key, threading.Lock())
    if m is None:
        with build_lock:  # a second request for the same thing waits here instead of computing it again
            with _matchers_lock:
                m = _matchers.get(key)
            if m is None:
                model = get_embedding_model() if cfg.method in ("semantic", "hybrid") else None
                try:
                    m = Matcher(g1, g2, cfg, model)
                except MatchTooLarge as e:
                    raise HTTPException(status_code=422, detail=str(e))
                with _matchers_lock:
                    _matchers[key] = m
                    _matcher_build_locks.pop(key, None)
                    while len(_matchers) > MATCHER_CACHE_SIZE:
                        _matchers.popitem(last=False)
    if not reverse:
        return m
    if getattr(m, "_reversed", None) is None:
        m._reversed = m.transposed()      
    return m._reversed


def link_type_uri(lt: LinkType) -> Optional[str]:
    """The predicate URI of a link type, whichever of the two columns holds it."""
    for v in (lt.value, lt.inner):
        if v and v.startswith("http"):
            return v
    return None


def suggestions_path(project_id: int, method: str, node_uri: str) -> str:
    h = hashlib.sha1(node_uri.encode("utf-8")).hexdigest()[:12]
    return os.path.join(SUGGESTIONS_DIR, f"{project_id}_{method}_{h}.json")
 
 
@app.get("/match-config")
def match_config():
    descriptions = {
        "jaro_winkler": "Character similarity of labels (typos, inflection), same language only",
        "token_set": "Word overlap of labels ignoring order, same language only",
        "dice": "Character-bigram overlap of labels, same language only",
        "notation": "Identical skos:notation code",
        "label_embedding": "Meaning of labels (multilingual model)",
        "concept_embedding": "Meaning of label + alt labels + definition",
        "definition_embedding": "Meaning of definitions",
        "definition_tfidf": "Weighted keyword overlap of definitions",
        "parent": "Share of parents that are aligned",
        "child": "Share of children that are aligned",
        "sibling": "Share of siblings that are aligned",
        "ancestor_path": "Share of the whole ancestor path that is aligned",
        "depth": "Same depth in the hierarchy",
        "subtree": "Similar subtree size",
    }
    return {"weights": DEFAULT_WEIGHTS, "groups": SIGNAL_GROUPS, "descriptions": descriptions,
            "methods": ["lexical", "semantic", "hybrid"], "embedding_model": EMBEDDING_MODEL_NAME}
 
 
@app.get("/projects/{project_id}/suggestions")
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
    project = get_viewable_project(db, project_id, current_user)
    cfg = build_config(method, use_context, structural_threshold, propagation_iterations, candidate_floor, weights)
    node = URIRef(node_uri)
 
    m = get_matcher(db, project, cfg)
    source_file = 1
    if node not in m.idx1.pos:
        m = get_matcher(db, project, cfg, reverse=True)
        source_file = 2
        if node not in m.idx1.pos:
            raise HTTPException(status_code=404, detail="Concept not found (or it has no label) in either file")
 
    result = m.suggestions_for(node, min_threshold, top_k)
    result.update({"method": method, "source_file": source_file, "parameters": {
        "min_threshold": min_threshold, "structural_threshold": structural_threshold,
        "propagation_iterations": propagation_iterations, "use_context": use_context, "weights": cfg.weights,
    }, "summary": m.summary()})
    with open(suggestions_path(project_id, method, node_uri), "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    return result
 
 
@app.get("/projects/{project_id}/suggestions_full", include_in_schema=False)
def suggestions_full_alias(project_id: int, node_uri: str = Query(...), min_threshold: float = Query(0.4),
                           top_k: int = Query(20), db: Session = Depends(get_db), current_user: User = Depends(get_current_user)):
    return get_suggestions(project_id, node_uri, "lexical", min_threshold, top_k, False, 0.6, 2, 0.35, None, db, current_user)
 
 
@app.get("/projects/{project_id}/suggestions_semantic", include_in_schema=False)
def suggestions_semantic_alias(project_id: int, node_uri: str = Query(...), min_threshold: float = Query(0.5),
                               top_k: int = Query(20), use_context: bool = Query(False),
                               db: Session = Depends(get_db), current_user: User = Depends(get_current_user)):
    return get_suggestions(project_id, node_uri, "hybrid", min_threshold, top_k, use_context, 0.6, 2, 0.35, None, db, current_user)
 
 
@app.get("/projects/{project_id}/suggestions/read")
def read_suggestions(project_id: int, node_uri: str = Query(...), method: str = Query("hybrid"),
                     db: Session = Depends(get_db), current_user: User = Depends(get_current_user)):
    get_viewable_project(db, project_id, current_user)
    path = suggestions_path(project_id, method, node_uri)
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="No saved suggestions for this node. Generate them first.")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
 
 
@app.get("/projects/{project_id}/alignment")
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
    project = get_viewable_project(db, project_id, current_user)
    cfg = build_config(method, use_context, structural_threshold, propagation_iterations, 0.35, weights)
    m = get_matcher(db, project, cfg)
    pairs = m.global_alignment(min_threshold)
    by_rel: Dict[str, int] = {}
    for p in pairs:
        by_rel[p["suggested_relation"]] = by_rel.get(p["suggested_relation"], 0) + 1
    return {"project_id": project_id, "method": method, "min_threshold": min_threshold,
            "pairs": pairs, "count": len(pairs), "by_relation": by_rel, "summary": m.summary()}
 
 
class EvaluateRequest(BaseModel):
    pairs: Optional[List[List[str]]] = None       
    use_existing_mappings: bool = False           
    use_project_links: bool = False             
    method: str = "hybrid"
    min_threshold: float = 0.6
    use_context: bool = False
    structural_threshold: float = 0.6
    propagation_iterations: int = 2
    weights: Optional[Dict[str, float]] = None

 
@app.post("/projects/{project_id}/alignment/evaluate")
def evaluate_alignment(project_id: int, req: EvaluateRequest, db: Session = Depends(get_db),
                       current_user: User = Depends(get_current_user)):
    project = get_viewable_project(db, project_id, current_user)
    cfg = build_config(req.method, req.use_context, req.structural_threshold, req.propagation_iterations, 0.35,
                       json.dumps(req.weights) if req.weights else None)
    m = get_matcher(db, project, cfg)
 
    reference: List[Tuple[str, str]] = [tuple(p) for p in (req.pairs or []) if len(p) == 2]
    if req.use_existing_mappings:
        reference += [(str(m.idx1.uris[i]), str(m.idx2.uris[j])) for (i, j) in m.existing]
    if req.use_project_links:
        u1 = {str(u) for u in m.idx1.uris}
        for l in db.query(Link).filter(Link.project_id == project_id).all():
            a, b = (l.source_node, l.target_node) if l.source_node in u1 else (l.target_node, l.source_node)
            reference.append((a, b))
    if not reference:
        raise HTTPException(status_code=400, detail="No reference pairs: send pairs, or set use_existing_mappings / use_project_links")
    return {"method": req.method, "weights": cfg.weights, **m.evaluate(reference, req.min_threshold)}
 
 
class AcceptRequest(BaseModel):
    method: str = "hybrid"
    min_threshold: float = 0.8
    relations: Optional[List[str]] = None         
    use_context: bool = False
    structural_threshold: float = 0.6
    propagation_iterations: int = 2
    weights: Optional[Dict[str, float]] = None
 
 
@app.post("/projects/{project_id}/alignment/accept")
def accept_alignment(project_id: int, req: AcceptRequest, db: Session = Depends(get_db),
                     current_user: User = Depends(get_current_user)):
    project = get_owned_project(db, project_id, current_user)
    cfg = build_config(req.method, req.use_context, req.structural_threshold, req.propagation_iterations, 0.35,
                       json.dumps(req.weights) if req.weights else None)
    m = get_matcher(db, project, cfg)

    type_for: Dict[str, int] = {}
    for lt in db.query(LinkType).all():
        uri = link_type_uri(lt) or ""
        for rel in ("exactMatch", "closeMatch", "broadMatch", "narrowMatch", "relatedMatch"):
            if uri.startswith(str(SKOS)) and uri.endswith(rel):
                type_for.setdefault(rel, lt.id)
    if not type_for:
        raise HTTPException(status_code=400, detail="No SKOS mapping link types found in link_types (need a SKOS URI ending in exactMatch, closeMatch, ... in value or inner)")
 
    created, skipped = 0, []
    for p in m.global_alignment(req.min_threshold):
        rel = p["suggested_relation"]
        if req.relations and rel not in req.relations:
            continue
        lt_id = type_for.get(rel)
        if not lt_id:
            skipped.append({"pair": [p["node1"], p["node2"]], "reason": f"no link type for {rel}"})
            continue
        exists = db.query(Link).filter(Link.project_id == project_id, Link.source_node == p["node1"],
                                       Link.target_node == p["node2"]).first()
        if exists:
            continue
        db.add(Link(project_id=project_id, user_id=current_user.id, source_node=p["node1"], target_node=p["node2"],
                    link_type_id=lt_id, suggestion_score=round(p["similarity"] * 100, 1), upvote=0, downvote=0))
        created += 1
    db.commit()
    return {"created": created, "skipped": skipped}


# Graph view (force-directed) 
def collect_hierarchy(g: Graph) -> Dict[str, Dict[str, Any]]:
    subjects = set(g.subjects(RDF.type, SKOS.Concept)) | set(g.subjects(SKOS.inScheme, None))
    for prop in (SKOS.broader, SKOS.narrower, RDFS.subClassOf):
        for s, _, o in g.triples((None, prop, None)):
            subjects |= {s, o}
    if not subjects:
        for prop in (SKOS.prefLabel, RDFS.label):
            subjects |= set(g.subjects(prop, None))
    subjects = {s for s in subjects if isinstance(s, URIRef) and (s, RDF.type, SKOS.ConceptScheme) not in g}

    concepts = {str(s): {"uri": str(s), "label": get_primary_label(g, s) or local_name(str(s)),
                         "parents": [], "children": [], "related": [], "mappings": []} for s in subjects}

    def edge(child: str, parent: str) -> None:
        if child != parent and child in concepts and parent in concepts and parent not in concepts[child]["parents"]:
            concepts[child]["parents"].append(parent)
            concepts[parent]["children"].append(child)

    for s, _, o in g.triples((None, SKOS.broader, None)):
        edge(str(s), str(o))
    for s, _, o in g.triples((None, RDFS.subClassOf, None)):
        edge(str(s), str(o))
    for s, _, o in g.triples((None, SKOS.narrower, None)):
        edge(str(o), str(s))
    for s, _, o in g.triples((None, SKOS.related, None)):
        if str(s) in concepts and str(o) in concepts:
            concepts[str(s)]["related"].append(str(o))
    for prop in (SKOS.exactMatch, SKOS.closeMatch, SKOS.broadMatch, SKOS.narrowMatch, SKOS.relatedMatch):
        for s, _, o in g.triples((None, prop, None)):
            if str(s) in concepts:
                concepts[str(s)]["mappings"].append((str(o), local_name(str(prop))))
    return concepts


@app.get("/files/{file_id}/graph")
def get_file_graph(
    file_id: int,
    root: Optional[str] = Query(None, description="Concept URI to start from; default = top concepts"),
    depth: int = Query(2, ge=1, le=10),
    max_nodes: int = Query(300, ge=10, le=3000),
    include_related: bool = Query(True),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    file = get_accessible_file(db, file_id, current_user)
    g = load_parsed_graph(file, db)
    concepts = collect_hierarchy(g)
    if not concepts:
        return {"nodes": [], "links": [], "total_concepts": 0, "truncated": False}

    if root:
        if root not in concepts:
            raise HTTPException(status_code=404, detail="Root concept not found")
        frontier = [root]
    else:
        frontier = [str(o) for _, _, o in g.triples((None, SKOS.hasTopConcept, None)) if str(o) in concepts]
        frontier += [str(s) for s, _, _ in g.triples((None, SKOS.topConceptOf, None)) if str(s) in concepts]
        if not frontier:
            frontier = [u for u, c in concepts.items() if not c["parents"]]
        frontier = sorted(set(frontier), key=lambda u: concepts[u]["label"].lower())

    level = {u: 0 for u in frontier}
    order = list(frontier)
    truncated = False
    i = 0
    while i < len(order) and len(order) < max_nodes:
        u = order[i]; i += 1
        if level[u] >= depth:
            continue
        for ch in sorted(concepts[u]["children"], key=lambda x: concepts[x]["label"].lower()):
            if ch not in level:
                if len(order) >= max_nodes:
                    truncated = True; break
                level[ch] = level[u] + 1
                order.append(ch)
    if any(level[u] < depth and any(ch not in level for ch in concepts[u]["children"]) for u in order):
        truncated = True

    included = set(order)
    nodes = [{
        "id": u, "name": concepts[u]["label"], "depth": level[u],
        "children": len(concepts[u]["children"]),
        "hidden_children": sum(1 for ch in concepts[u]["children"] if ch not in included),
        "has_definition": bool(get_definition(g, URIRef(u))),
    } for u in order]

    links, seen = [], set()
    def add_link(a: str, b: str, rel: str) -> None:
        if a in included and b in included and (a, b, rel) not in seen:
            seen.add((a, b, rel)); links.append({"source": a, "target": b, "relation": rel})
    for u in order:
        for p in concepts[u]["parents"]:
            add_link(u, p, "broader")
        if include_related:
            for r in concepts[u]["related"]:
                add_link(u, r, "related")
            for tgt, rel in concepts[u]["mappings"]:
                add_link(u, tgt, rel)

    return {"nodes": nodes, "links": links, "total_concepts": len(concepts),
            "shown": len(nodes), "truncated": truncated, "root": root}
 
if __name__ == "__main__":
    import uvicorn
 
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)