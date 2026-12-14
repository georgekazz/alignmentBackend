"""Where AlignMe keeps its files on disk.

    uploads/
      users/<user id>/<file id>/<original name>   the uploaded vocabulary
      users/<user id>/<file id>/triples.nt        the parsed copy every endpoint reads
      projects/<project id>/project.json          what the project is made of
      projects/<project id>/suggestions/          saved matching results of the project
      tmp/                                        uploads still being received

A file belongs to the user who uploaded it and can be used by many projects, so it lives in
its owner's folder and project.json points to it instead of holding a copy.

Paths stored in the database are relative to UPLOAD_DIR and use "/", so the folder can be
moved and the same database works on Windows and in Docker. Older rows ("uploads\\x.rdf")
still resolve; `python -m app.storage` moves their files into this layout.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import uuid
from typing import Iterable, List, Optional

from app.config import BASE_DIR, log, settings
from app.models import File, Project, utcnow

TRIPLES_NAME = "triples.nt"
MANIFEST_NAME = "project.json"


# --------------------------------------------------------------------------- folders
def _root() -> str:
    return os.path.realpath(settings.upload_dir)


def inside_uploads(path: str) -> bool:
    """True if `path` is inside UPLOAD_DIR: nothing outside it is ever moved or deleted."""
    real, root = os.path.realpath(path), _root()
    return real != root and real.startswith(root + os.sep)


def relative(path: str) -> str:
    return os.path.relpath(path, settings.upload_dir).replace(os.sep, "/")


def file_dir(file: File) -> str:
    return os.path.join(settings.upload_dir, "users", str(file.owner_id or "unowned"), str(file.id))


def project_dir(project_id: int) -> str:
    return os.path.join(settings.upload_dir, "projects", str(project_id))


def suggestions_dir(project_id: int) -> str:
    return os.path.join(project_dir(project_id), "suggestions")


def tmp_dir() -> str:
    path = os.path.join(settings.upload_dir, "tmp")
    os.makedirs(path, exist_ok=True)
    return path


# --------------------------------------------------------------------------- files
def resource_path(file: File) -> str:
    """Absolute path of the original upload."""
    raw = (file.resource or "").replace("\\", "/")
    if os.path.isabs(raw):
        return raw
    parts = [p for p in raw.split("/") if p not in ("", ".")]
    candidates = [os.path.join(settings.upload_dir, *parts)]
    if parts and parts[0] == "uploads":  # old rows: relative to the app package
        candidates += [os.path.join(settings.upload_dir, *parts[1:]), os.path.join(BASE_DIR, *parts)]
    return next((c for c in candidates if os.path.exists(c)), candidates[0])


def triples_path_for(file: File) -> str:
    return os.path.join(file_dir(file), TRIPLES_NAME)


def legacy_triples_paths(file: File) -> List[str]:
    """Where versions before the per-user folders kept the parsed copy."""
    base = os.path.splitext(file.filename or "")[0]
    old = os.path.join(settings.upload_dir, "triples")
    return [os.path.join(old, f"file_{file.id}_triples.nt"),
            os.path.join(old, "".join(c for c in base if c.isalnum() or c in ("-", "_")) + "_triples.nt")]


def new_tmp_path() -> str:
    return os.path.join(tmp_dir(), uuid.uuid4().hex)


def place_upload(file: File, tmp_path: str, original: str) -> None:
    """Move a received upload into the file's folder (the row must have an id)."""
    folder = file_dir(file)
    os.makedirs(folder, exist_ok=True)
    target = os.path.join(folder, original)
    os.replace(tmp_path, target)
    file.resource = relative(target)


def remove_file_storage(file: File) -> None:
    folder = file_dir(file)
    if os.path.isdir(folder) and inside_uploads(folder):
        shutil.rmtree(folder, ignore_errors=True)
    for p in [resource_path(file), *legacy_triples_paths(file)[:1]]:  # old layout
        if os.path.isfile(p) and inside_uploads(p):
            os.remove(p)


# --------------------------------------------------------------------------- projects
def write_project_manifest(project: Project) -> None:
    """project.json: a readable record of what a project folder belongs to."""
    folder = project_dir(project.id)
    try:
        os.makedirs(os.path.join(folder, "suggestions"), exist_ok=True)
        files = []
        for side, f in (("file1", project.file1), ("file2", project.file2)):
            if f is not None:
                files.append({"side": side, "id": f.id, "filename": f.filename, "owner_id": f.owner_id,
                              "path": relative(resource_path(f)), "triples": relative(triples_path_for(f))})
        manifest = {"id": project.id, "name": project.name, "owner_id": project.user_id,
                    "public": bool(project.public),
                    "created_at": project.created_at.isoformat() if project.created_at else None,
                    "updated_at": utcnow().isoformat(), "files": files}
        tmp = os.path.join(folder, MANIFEST_NAME + ".tmp")
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(manifest, fh, ensure_ascii=False, indent=2)
        os.replace(tmp, os.path.join(folder, MANIFEST_NAME))
    except OSError as e:  # the manifest is informational; never fail a request over it
        log.warning("Could not write the manifest of project %s: %s", project.id, e)


def remove_project_storage(project_id: int) -> None:
    folder = project_dir(project_id)
    if os.path.isdir(folder) and inside_uploads(folder):
        shutil.rmtree(folder, ignore_errors=True)
    for p in _legacy_project_files(project_id):
        os.remove(p)


def _legacy_project_files(project_id: int) -> List[str]:
    old = os.path.join(settings.upload_dir, "suggestions")
    return [p for p in glob.glob(os.path.join(old, f"{project_id}_*.json")) if inside_uploads(p)]


# --------------------------------------------------------------------------- migration
def organize(db, apply: bool = False, touched: Optional[set] = None) -> List[str]:
    """Move files of older versions into the per-user / per-project layout.

    Idempotent; with apply=False it only reports what it would do. Files outside UPLOAD_DIR
    are copied, never moved.
    """
    actions: List[str] = []

    touched = touched if touched is not None else set()

    def move(src: str, dst: str, copy: bool = False) -> None:
        shown = relative(src) if inside_uploads(src) else src
        actions.append(f"{'copy' if copy else 'move'} {shown} -> {relative(dst)}")
        touched.add(os.path.realpath(src))
        if apply:
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            (shutil.copy2 if copy else shutil.move)(src, dst)

    moved = {}  # old path -> new path, for old rows that share one upload
    for f in db.query(File).order_by(File.id).all():
        src, folder = resource_path(f), file_dir(f)
        target = os.path.join(folder, os.path.basename(src) or f.filename)
        if os.path.realpath(src) in moved:
            move(moved[os.path.realpath(src)], target, copy=True)
            if apply:
                f.resource = relative(target)
        elif not os.path.exists(src):
            actions.append(f"missing: file {f.id} '{f.filename}' ({f.resource}) is not on disk; upload it again")
        elif os.path.realpath(src) != os.path.realpath(target):
            moved[os.path.realpath(src)] = target
            move(src, target, copy=not inside_uploads(src))
            if apply:
                f.resource = relative(target)
        elif f.resource != relative(target):
            actions.append(f"fix path of file {f.id}: {f.resource} -> {relative(target)}")
            if apply:
                f.resource = relative(target)

        triples = triples_path_for(f)
        by_id, by_name = legacy_triples_paths(f)
        if os.path.isfile(by_id):
            if os.path.exists(triples):
                actions.append(f"delete duplicate {relative(by_id)}")
                touched.add(os.path.realpath(by_id))
                if apply:
                    os.remove(by_id)
            else:
                move(by_id, triples)
        elif os.path.isfile(by_name) and not os.path.exists(triples):
            move(by_name, triples, copy=True)  # other files of the same name may use it too

    for p in db.query(Project).order_by(Project.id).all():
        actions.append(f"write {relative(os.path.join(project_dir(p.id), MANIFEST_NAME))}")
        for old in _legacy_project_files(p.id):
            name = os.path.basename(old)[len(f"{p.id}_"):]
            move(old, os.path.join(suggestions_dir(p.id), name))
        if apply:
            db.flush()
            write_project_manifest(p)

    if apply:
        db.commit()
    return actions


def leftovers(skip: Optional[set] = None) -> List[str]:
    """Files in UPLOAD_DIR that no longer belong to the layout (left for you to review)."""
    skip = skip or set()
    keep = {"users", "projects", "tmp"}
    out = []
    for name in sorted(os.listdir(settings.upload_dir)):
        path = os.path.join(settings.upload_dir, name)
        if name in keep:
            continue
        if os.path.isdir(path):
            out += [relative(os.path.join(path, n)) for n in sorted(os.listdir(path))
                    if os.path.realpath(os.path.join(path, n)) not in skip] or [relative(path) + "/"]
        elif os.path.realpath(path) not in skip:
            out.append(name)
    return out


def main(argv: Optional[Iterable[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Move uploads into the per-user / per-project folder layout.")
    parser.add_argument("--apply", action="store_true", help="do it (without this flag: only show what would happen)")
    args = parser.parse_args(argv)

    from app.database import SessionLocal, ensure_schema
    ensure_schema()
    db = SessionLocal()
    touched: set = set()
    try:
        actions = organize(db, apply=args.apply, touched=touched)
    finally:
        db.close()
    print(("Done:" if args.apply else "Would do (run again with --apply):"))
    for a in actions:
        print("  " + a)
    print(f"Uploads folder: {settings.upload_dir}")
    rest = leftovers(skip=set() if args.apply else touched)
    if rest:
        print("Not used by any file or project; review and delete by hand (nothing here is deleted):")
        for r in rest:
            print("  " + r)


if __name__ == "__main__":
    main()
