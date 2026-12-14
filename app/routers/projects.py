from typing import Any, Dict, List

from fastapi import APIRouter, Depends, HTTPException, Query
from rdflib import URIRef
from sqlalchemy import func
from sqlalchemy.orm import Session, aliased

from app import storage
from app.access import get_accessible_file, get_owned_project, get_viewable_project
from app.alignment import project_files
from app.auth import get_current_user
from app.database import get_db
from app.models import File, Link, Project, User, Vote
from app.rdf_utils import load_parsed_graph, node_details_from_graph, project_tree, triples_path_for
from app.schemas import ProjectCreate, ProjectResponse, ProjectUpdate

router = APIRouter(tags=["projects"])


def _project_rows(db: Session, *filters) -> List[Dict[str, Any]]:
    F1, F2 = aliased(File), aliased(File)
    link_counts = (db.query(Link.project_id, func.count(Link.id).label("n"))
                   .group_by(Link.project_id).subquery())
    rows = (
        db.query(Project, F1.filename.label("file1_name"), F2.filename.label("file2_name"),
                 User.name.label("owner_name"), func.coalesce(link_counts.c.n, 0).label("links"))
        .outerjoin(F1, Project.file1_id == F1.id)
        .outerjoin(F2, Project.file2_id == F2.id)
        .outerjoin(User, Project.user_id == User.id)
        .outerjoin(link_counts, link_counts.c.project_id == Project.id)
        .filter(*filters)
        .order_by(Project.id.desc())
        .all()
    )
    return [{
        "id": p.id, "name": p.name, "public": bool(p.public),
        "file1_id": p.file1_id, "file2_id": p.file2_id,
        "file1_name": f1, "file2_name": f2,
        "owner_id": p.user_id, "owner_name": owner, "links_count": int(n),
        "created_at": p.created_at,
    } for p, f1, f2, owner, n in rows]


@router.get("/my-projects")
def get_my_projects(current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    return _project_rows(db, Project.user_id == current_user.id)


@router.get("/projects/shared")
def get_shared_projects(current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    """Projects other users have shared with everyone."""
    return _project_rows(db, Project.public.is_(True), Project.user_id != current_user.id)


def _response(project: Project, user: User) -> ProjectResponse:
    out = ProjectResponse.model_validate(project)
    out.is_owner = project.user_id == user.id
    return out


@router.get("/projects/{project_id}", response_model=ProjectResponse)
def get_project(project_id: int, db: Session = Depends(get_db), current_user: User = Depends(get_current_user)):
    return _response(get_viewable_project(db, project_id, current_user), current_user)


@router.post("/projects/", status_code=201)
def create_project(project: ProjectCreate, db: Session = Depends(get_db), current_user: User = Depends(get_current_user)):
    if project.file1_id == project.file2_id:
        raise HTTPException(status_code=400, detail="Choose two different files")
    file1 = get_accessible_file(db, project.file1_id, current_user)
    file2 = get_accessible_file(db, project.file2_id, current_user)
    not_parsed = [f.filename for f in (file1, file2) if not f.parsed]
    if not_parsed:
        raise HTTPException(status_code=400, detail=f"Parse these files first: {', '.join(not_parsed)}")
    new_project = Project(name=project.name, user_id=current_user.id, file1_id=file1.id, file2_id=file2.id,
                          public=project.public)
    db.add(new_project)
    db.commit()
    db.refresh(new_project)
    storage.write_project_manifest(new_project)  # creates uploads/projects/<id>/
    return {"message": "Project created successfully", "project_id": new_project.id,
            "files": [file1.filename, file2.filename]}


@router.patch("/projects/{project_id}", response_model=ProjectResponse)
def update_project(project_id: int, body: ProjectUpdate, db: Session = Depends(get_db),
                   current_user: User = Depends(get_current_user)):
    """Rename a project or share it with every user (public = true) so they can vote on its links."""
    project = get_owned_project(db, project_id, current_user)
    if body.name is not None:
        name = body.name.strip()
        if not name:
            raise HTTPException(status_code=400, detail="Project name is required")
        project.name = name
    if body.public is not None:
        project.public = body.public
    db.commit()
    db.refresh(project)
    storage.write_project_manifest(project)
    return _response(project, current_user)


@router.delete("/projects/{project_id}")
def delete_project(project_id: int, db: Session = Depends(get_db), current_user: User = Depends(get_current_user)):
    project = get_owned_project(db, project_id, current_user)
    link_ids = [lid for (lid,) in db.query(Link.id).filter(Link.project_id == project_id).all()]
    votes_deleted = 0
    if link_ids:
        votes_deleted = db.query(Vote).filter(Vote.link_id.in_(link_ids)).delete(synchronize_session=False)
    votes_deleted += db.query(Vote).filter(Vote.project_id == project_id).delete(synchronize_session=False)
    links_deleted = db.query(Link).filter(Link.project_id == project_id).delete(synchronize_session=False)
    name = project.name
    db.delete(project)
    db.commit()

    storage.remove_project_storage(project_id)
    return {"message": f"Project '{name}' deleted successfully", "deleted_project_id": project_id,
            "deleted_links": links_deleted, "deleted_votes": votes_deleted}


@router.get("/project-files/{project_id}")
def get_project_files(
    project_id: int,
    include_content: bool = Query(False, description="Also return the raw N-Triples text"),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Both files of a project with their concept trees."""
    project = get_viewable_project(db, project_id, current_user)
    out = []
    for file in project_files(db, project):
        g = load_parsed_graph(file, db)
        entry: Dict[str, Any] = {
            "id": file.id,
            "filename": file.filename,
            "original_filename": file.filename,
            "filetype": "nt",
            "status": file.status,
            "public": file.public,
            "created_at": file.created_at,
            "tree": project_tree(g),
            "triples_count": len(g),
        }
        if include_content:
            with open(triples_path_for(file), "r", encoding="utf-8") as f:
                entry["content"] = f.read()
        out.append(entry)
    return out


@router.get("/node-details/")
def node_details(
    project_id: int = Query(...),
    uri: str = Query(...),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    project = get_viewable_project(db, project_id, current_user)
    details: Dict[str, Any] = {}
    for file in project_files(db, project):
        d = node_details_from_graph(load_parsed_graph(file, db), URIRef(uri))
        if d:
            details.update(d)
            details.setdefault("_file_id", file.id)
    if not details:
        raise HTTPException(status_code=404, detail=f"{uri} was not found in the project files")
    file_id = details.pop("_file_id")
    return {"uri": uri, "file_id": file_id, "details": details}
