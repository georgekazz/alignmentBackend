"""End-to-end tests of the HTTP API (sqlite database, lexical matching)."""
from tests.conftest import FILE_A

A = "http://a.example/"
B = "http://b.example/"


# --------------------------------------------------------------------------- auth
def test_register_validates_input(client):
    assert client.post("/register", json={"name": "x", "email": "not-an-email", "password": "password123"}).status_code == 422
    assert client.post("/register", json={"name": "x", "email": "a@b.org", "password": "short"}).status_code == 422
    assert client.post("/register", json={"name": "  ", "email": "a@b.org", "password": "password123"}).status_code == 422


def test_register_login_me(client):
    r = client.post("/register", json={"name": "Ann", "email": "Ann@Example.org", "password": "password123"})
    assert r.status_code == 201
    assert client.post("/register", json={"name": "Ann", "email": "ann@example.org", "password": "password123"}).status_code == 400
    assert client.post("/login", json={"email": "ann@example.org", "password": "wrong-password"}).status_code == 401
    r = client.post("/login", json={"email": "ANN@example.org", "password": "password123"})  # case-insensitive
    assert r.status_code == 200
    token = r.json()["access_token"]
    me = client.get("/me", headers={"Authorization": f"Bearer {token}"}).json()
    assert me["name"] == "Ann" and me["email"] == "ann@example.org"
    assert client.get("/me", headers={"Authorization": "Bearer garbage"}).status_code == 401
    # OAuth2 form login used by /docs
    assert client.post("/token", data={"username": "ann@example.org", "password": "password123"}).status_code == 200


def test_health(client):
    assert client.get("/health").json() == {"status": "ok", "database": "ok"}


# --------------------------------------------------------------------------- files
def test_upload_rejects_bad_files(client, make_user):
    h = make_user()
    r = client.post("/files/upload", headers=h, files={"uploaded_file": ("x.pdf", b"%PDF", "application/pdf")})
    assert r.status_code == 400
    r = client.post("/files/upload", headers=h, files={"uploaded_file": ("x.ttl", b"", "text/turtle")})
    assert r.status_code == 400
    r = client.post("/files/upload", headers=h, files={"uploaded_file": ("x.ttl", b"x" * (2 * 1024 * 1024), "text/turtle")})
    assert r.status_code == 413
    r = client.post("/files/upload", headers=h, files={"uploaded_file": ("bad.ttl", b"this is not turtle", "text/turtle")})
    fid = r.json()["id"]
    assert client.post(f"/files/{fid}/parse", headers=h).status_code == 422
    assert client.get(f"/files/{fid}", headers=h).json()["status"] == "error"


def test_old_file_record_endpoint_is_gone(client, make_user):
    # it let users point a file record at any path on the server
    h = make_user()
    r = client.post("/files/", headers=h, json={"filename": "x.rdf", "resource": "/etc/passwd"})
    assert r.status_code == 405


def test_file_privacy_and_ownership(client, project, make_user):
    h, pid, (f1, f2) = project
    other = make_user()
    assert client.get(f"/files/{f1}", headers=other).status_code == 404       # private
    assert all(f["id"] != f1 for f in client.get("/my-files", headers=other).json())
    mine = client.get("/my-files", headers=h).json()
    assert {f["id"] for f in mine} >= {f1, f2} and all("owner_id" in f for f in mine)

    assert client.patch(f"/files/{f1}", headers=other, json={"public": True}).status_code == 404
    assert client.patch(f"/files/{f1}", headers=h, json={"public": True}).json()["public"] is True
    assert client.get(f"/files/{f1}", headers=other).status_code == 200      # now public
    assert client.delete(f"/files/{f1}", headers=other).status_code == 404   # but not theirs
    assert client.delete(f"/files/{f1}", headers=h).status_code == 409       # used by a project


def test_browse_file(client, project):
    h, _, (f1, _) = project
    labels = client.get(f"/files/{f1}/skos", headers=h).json()
    assert labels["count"] == 6 and labels["labels"][0]["label"] == "Animal"
    tree = client.get(f"/files/{f1}/skos-tree", headers=h).json()
    assert [n["label"] for n in tree] == ["Animal"]
    assert {c["label"] for c in tree[0]["children"]} == {"Bird", "Mammal"}
    graph = client.get(f"/files/{f1}/graph?depth=1", headers=h).json()
    assert graph["total_concepts"] == 6 and graph["shown"] == 3 and not graph["truncated"]
    assert next(n for n in graph["nodes"] if n["name"] == "Mammal")["hidden_children"] == 2
    assert client.get(f"/files/{f1}/graph?depth=3&max_nodes=10", headers=h).json()["shown"] == 6
    d = client.get(f"/node-details-skostree/?file_id={f1}&uri={A}dog", headers=h).json()
    assert d["details"]["prefLabel"] == "Dog"


# --------------------------------------------------------------------------- projects & matching
def test_project_view(client, project):
    h, pid, _ = project
    p = client.get(f"/projects/{pid}", headers=h).json()
    assert p["name"] == "Animals" and p["is_owner"] and p["public"] is False
    files = client.get(f"/project-files/{pid}", headers=h).json()
    assert files[0]["tree"]["name"] == "Animals A"          # concept scheme becomes the root
    assert files[0]["tree"]["children"][0]["name"] == "Animal"
    projects = client.get("/my-projects", headers=h).json()
    assert projects[0]["id"] == pid and projects[0]["links_count"] == 0


def test_suggestions_from_either_side(client, project):
    h, pid, _ = project
    r = client.get(f"/projects/{pid}/suggestions", headers=h,
                   params={"node_uri": A + "eagle", "method": "lexical", "min_threshold": 0.3})
    assert r.status_code == 200
    data = r.json()
    assert data["source_file"] == 1 and data["suggestions"][0]["node2"] == B + "eagle"
    r = client.get(f"/projects/{pid}/suggestions", headers=h, params={"node_uri": B + "cat", "method": "lexical"})
    assert r.json()["source_file"] == 2 and r.json()["suggestions"][0]["node2"] == A + "cat"
    r = client.get(f"/projects/{pid}/suggestions", headers=h, params={"node_uri": "http://nowhere/x", "method": "lexical"})
    assert r.status_code == 404
    r = client.get(f"/projects/{pid}/suggestions", headers=h, params={"node_uri": A + "cat", "method": "magic"})
    assert r.status_code == 400
    r = client.get(f"/projects/{pid}/suggestions", headers=h,
                   params={"node_uri": A + "cat", "method": "lexical", "weights": '{"nonsense": 1}'})
    assert r.status_code == 400


def test_alignment_accept_and_evaluate(client, project):
    h, pid, _ = project
    al = client.get(f"/projects/{pid}/alignment", headers=h, params={"method": "lexical", "min_threshold": 0.5}).json()
    assert al["count"] == 6
    r = client.post(f"/projects/{pid}/alignment/accept", headers=h,
                    json={"method": "lexical", "min_threshold": 0.9, "relations": ["exactMatch"]}).json()
    assert r["created"] >= 1
    again = client.post(f"/projects/{pid}/alignment/accept", headers=h,
                        json={"method": "lexical", "min_threshold": 0.9, "relations": ["exactMatch"]}).json()
    assert again["created"] == 0 and again["already_linked"] == r["created"]

    ev = client.post(f"/projects/{pid}/alignment/evaluate", headers=h,
                     json={"method": "lexical", "min_threshold": 0.5, "use_project_links": True}).json()
    assert ev["recall"] == 1.0

    cmp = client.get(f"/projects/{pid}/compare", headers=h,
                     params={"source": A + "cat", "target": B + "dog", "method": "lexical"}).json()
    assert cmp["rank"] > 1 and cmp["best_for_source"]["node2"] == B + "cat"


# --------------------------------------------------------------------------- links, votes, sharing
def _make_link(client, h, pid, src=A + "dog", tgt=B + "dog"):
    types = client.get("/link-types?group=SKOS").json()
    exact = next(t for t in types if t["uri"].endswith("#exactMatch"))
    assert exact["name"] == "Exact Match"
    r = client.post("/links/", headers=h, json={"project_id": pid, "source_node": src, "target_node": tgt,
                                                "link_type_id": exact["id"], "suggestion_score": 87.5})
    assert r.status_code == 200, r.text
    return r.json()


def test_links_have_labels_and_votes(client, project):
    h, pid, _ = project
    link = _make_link(client, h, pid)
    assert link["source_label"] == "Dog" and link["target_label"] == "Domestic dog"
    assert link["suggestion_score"] == 87.5 and link["created_at"]
    assert _make_link(client, h, pid)["id"] == link["id"]     # no duplicates

    r = client.post(f"/links/{link['id']}/vote", headers=h, json={"type": "upvote"}).json()
    assert r["upvote"] == 1 and r["my_vote"] == 1
    r = client.post(f"/links/{link['id']}/vote", headers=h, json={"type": "downvote"}).json()
    assert r["upvote"] == 0 and r["downvote"] == 1
    listed = client.get(f"/projects/{pid}/links", headers=h).json()
    assert listed[0]["my_vote"] == -1
    r = client.post(f"/links/{link['id']}/vote", headers=h, json={"type": "remove"}).json()
    assert r["downvote"] == 0

    exported = client.get(f"/projects/{pid}/export?format=turtle", headers=h)
    assert exported.status_code == 200 and "skos:exactMatch" in exported.text
    meta = client.get(f"/projects/{pid}/export?format=turtle&with_metadata=true", headers=h).text
    assert "align:measure" in meta
    js = client.get(f"/projects/{pid}/export-links", headers=h).json()
    assert js["links"][0]["source_label"] == "Dog" and js["links"][0]["predicate"].endswith("exactMatch")


def test_sharing_lets_others_view_and_vote(client, project, make_user):
    h, pid, _ = project
    link = _make_link(client, h, pid, A + "cat", B + "cat")
    other = make_user("Bob")
    assert client.get(f"/projects/{pid}", headers=other).status_code == 403
    assert client.post(f"/links/{link['id']}/vote", headers=other, json={"type": "upvote"}).status_code == 403
    assert all(l["id"] != link["id"] for l in client.get("/links-vote", headers=other).json())

    assert client.patch(f"/projects/{pid}", headers=other, json={"public": True}).status_code == 404
    assert client.patch(f"/projects/{pid}", headers=h, json={"public": True, "name": "Shared animals"}).json()["public"]

    p = client.get(f"/projects/{pid}", headers=other).json()
    assert p["name"] == "Shared animals" and p["is_owner"] is False
    assert any(s["id"] == pid for s in client.get("/projects/shared", headers=other).json())
    assert client.get(f"/project-files/{pid}", headers=other).status_code == 200
    votable = client.get("/links-vote", headers=other).json()
    assert any(l["id"] == link["id"] and l["source_label"] == "Cat" for l in votable)
    assert client.post(f"/links/{link['id']}/vote", headers=other, json={"type": "upvote"}).json()["upvote"] == 1
    # others may not delete the owner's link or the project; the owner may delete others' links
    assert client.delete(f"/links/{link['id']}", headers=other).status_code == 404
    assert client.delete(f"/projects/{pid}", headers=other).status_code == 404
    theirs = _make_link(client, other, pid, A + "bird", B + "birds")
    assert client.delete(f"/links/{theirs['id']}", headers=h).status_code == 200


def test_delete_project_and_then_files(client, project):
    h, pid, (f1, f2) = project
    _make_link(client, h, pid)
    r = client.delete(f"/projects/{pid}", headers=h).json()
    assert r["deleted_links"] == 1
    assert client.get(f"/projects/{pid}", headers=h).status_code == 404
    assert client.delete(f"/files/{f1}", headers=h).status_code == 200
    assert client.get(f"/files/{f1}", headers=h).status_code == 404


def test_project_needs_two_parsed_files(client, make_user):
    h = make_user()
    ids = []
    for name in ("x.ttl", "y.ttl"):
        ids.append(client.post("/files/upload", headers=h,
                               files={"uploaded_file": (name, FILE_A.encode(), "text/turtle")}).json()["id"])
    assert client.post("/projects/", headers=h, json={"name": "p", "file1_id": ids[0], "file2_id": ids[0]}).status_code == 400
    r = client.post("/projects/", headers=h, json={"name": "p", "file1_id": ids[0], "file2_id": ids[1]})
    assert r.status_code == 400 and "Parse" in r.json()["detail"]
