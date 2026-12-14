"""The on-disk layout: uploads/users/<user>/<file>/ and uploads/projects/<project>/."""
import json
import os

from app import storage
from app.config import settings
from app.database import SessionLocal
from app.models import File, Project
from tests.conftest import FILE_A, FILE_B

A = "http://a.example/"


def _up(*parts):
    return os.path.join(settings.upload_dir, *parts)


def _resource(file_id):
    db = SessionLocal()
    try:
        return db.get(File, file_id).resource
    finally:
        db.close()


def test_files_and_projects_get_their_own_folders(client, project):
    h, pid, (f1, f2) = project
    me = client.get("/me", headers=h).json()["id"]

    assert _resource(f1) == f"users/{me}/{f1}/a.ttl"
    assert os.path.isfile(_up("users", str(me), str(f1), "a.ttl"))
    assert os.path.isfile(_up("users", str(me), str(f1), "triples.nt"))
    assert not os.listdir(_up("tmp"))  # nothing left half-uploaded

    manifest = json.load(open(_up("projects", str(pid), "project.json"), encoding="utf-8"))
    assert manifest["name"] == "Animals" and manifest["owner_id"] == me
    assert [f["path"] for f in manifest["files"]] == [f"users/{me}/{f1}/a.ttl", f"users/{me}/{f2}/b.ttl"]

    client.patch(f"/projects/{pid}", headers=h, json={"name": "Animals v2"})
    assert json.load(open(_up("projects", str(pid), "project.json"), encoding="utf-8"))["name"] == "Animals v2"

    r = client.get(f"/projects/{pid}/suggestions", headers=h, params={"node_uri": A + "dog", "method": "lexical"})
    assert r.status_code == 200
    assert os.listdir(_up("projects", str(pid), "suggestions"))

    assert client.delete(f"/projects/{pid}", headers=h).status_code == 200
    assert not os.path.exists(_up("projects", str(pid)))
    assert client.delete(f"/files/{f1}", headers=h).status_code == 200
    assert not os.path.exists(_up("users", str(me), str(f1)))
    assert os.path.exists(_up("users", str(me), str(f2)))  # only the deleted file's folder goes


def test_old_layout_still_works_and_is_organized(client, make_user):
    """Rows written by older versions: upload in the folder root, Windows path, triples in triples/."""
    h = make_user()
    me = client.get("/me", headers=h).json()["id"]
    db = SessionLocal()
    try:
        rows = []
        for name, body in (("old_a.ttl", FILE_A), ("old_b.ttl", FILE_B)):
            with open(_up(name), "w", encoding="utf-8") as fh:
                fh.write(body)
            f = File(filename=name, resource="uploads\\" + name, filetype="ttl", public=False, parsed=True,
                     status="parsed", owner_id=me)
            db.add(f)
            db.flush()
            rows.append(f)
        os.makedirs(_up("triples"), exist_ok=True)
        with open(_up("triples", "nonsense.nt"), "w") as fh:
            fh.write("")
        p = Project(name="Old", user_id=me, file1_id=rows[0].id, file2_id=rows[1].id)
        db.add(p)
        db.commit()
        ids, pid = [f.id for f in rows], p.id
    finally:
        db.close()

    # the API still finds the old files (and parses them into the new folder on demand)
    tree = client.get(f"/files/{ids[0]}/skos-tree", headers=h)
    assert tree.status_code == 200, tree.text
    assert os.path.isfile(_up("users", str(me), str(ids[0]), "triples.nt"))

    db = SessionLocal()
    try:
        preview = storage.organize(db, apply=False)
        assert any("old_a.ttl" in a for a in preview)
        assert os.path.isfile(_up("old_a.ttl"))  # a dry run changes nothing
        storage.organize(db, apply=True)
    finally:
        db.close()

    assert not os.path.exists(_up("old_a.ttl"))
    for fid, name in zip(ids, ("old_a.ttl", "old_b.ttl")):
        assert os.path.isfile(_up("users", str(me), str(fid), name))
        assert _resource(fid) == f"users/{me}/{fid}/{name}"
    assert os.path.isfile(_up("projects", str(pid), "project.json"))
    assert "triples/nonsense.nt" in storage.leftovers()
    r = client.get(f"/projects/{pid}/alignment", headers=h, params={"method": "lexical"})
    assert r.status_code == 200, r.text

    db = SessionLocal()
    try:
        again = storage.organize(db, apply=True)
    finally:
        db.close()
    assert not [a for a in again if a.startswith(("move", "copy", "fix"))]  # nothing left to move
