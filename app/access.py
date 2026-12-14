"""Who may see or change what.

* files: the owner, or everyone when the file is public
* projects: the owner may do everything; when a project is shared (public) every signed-in
  user may open it, add links and vote
* links: the creator or the project owner may delete a link
"""
from fastapi import HTTPException
from sqlalchemy.orm import Session

from app.models import File, Link, Project, User


def can_access_file(file: File, user: User) -> bool:
    return bool(file.public) or file.owner_id == user.id


def get_accessible_file(db: Session, file_id: int, user: User) -> File:
    file = db.get(File, file_id)
    if not file or not can_access_file(file, user):
        raise HTTPException(status_code=404, detail="File not found")
    return file


def get_owned_file(db: Session, file_id: int, user: User) -> File:
    file = db.get(File, file_id)
    if not file or file.owner_id != user.id:
        raise HTTPException(status_code=404, detail="File not found or it belongs to another user")
    return file


def get_owned_project(db: Session, project_id: int, user: User) -> Project:
    project = db.get(Project, project_id)
    if not project or project.user_id != user.id:
        raise HTTPException(status_code=404, detail="Project not found")
    return project


def get_viewable_project(db: Session, project_id: int, user: User) -> Project:
    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    if project.user_id != user.id and not project.public:
        raise HTTPException(status_code=403, detail="This project is private")
    return project


def can_delete_link(db: Session, link: Link, user: User) -> bool:
    if link.user_id == user.id:
        return True
    project = db.get(Project, link.project_id)
    return bool(project and project.user_id == user.id)
