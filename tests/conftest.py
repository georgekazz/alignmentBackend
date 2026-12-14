import os
import sys
import tempfile

import pytest

# Configure the app for tests before it is imported: sqlite database, temporary upload folder.
_TMP = tempfile.mkdtemp(prefix="alignme-test-")
os.environ["DATABASE_URL"] = f"sqlite:///{os.path.join(_TMP, 'test.db')}"
os.environ["UPLOAD_DIR"] = os.path.join(_TMP, "uploads")
os.environ["SECRET_KEY"] = "test-secret"
os.environ["MAX_UPLOAD_MB"] = "1"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi.testclient import TestClient  # noqa: E402

from app.database import SessionLocal  # noqa: E402
from app.main import app  # noqa: E402
from app.models import LinkType  # noqa: E402

SKOS_NS = "http://www.w3.org/2004/02/skos/core#"
LINK_TYPES = [
    ("SKOS", SKOS_NS + "exactMatch", "Exact Match"),
    ("SKOS", SKOS_NS + "narrowMatch", "Narrow Match"),
    ("SKOS", SKOS_NS + "broadMatch", "Broad Match"),
    ("SKOS", SKOS_NS + "relatedMatch", "Related Match"),
    ("SKOS", SKOS_NS + "closeMatch", "Close Match"),
    ("OWL", "http://www.w3.org/2002/07/owl#sameAs", "Same As"),
]


@pytest.fixture(scope="session")
def client():
    with TestClient(app) as c:  # runs the lifespan (creates the tables)
        db = SessionLocal()
        if not db.query(LinkType).count():
            for group, uri, name in LINK_TYPES:  # same layout as the Laravel seeder
                db.add(LinkType(user_id=0, group=group, inner=uri, value=name, public=True))
            db.commit()
        db.close()
        yield c


_counter = iter(range(10_000))


@pytest.fixture
def make_user(client):
    def make(name="Tester"):
        email = f"user{next(_counter)}@example.org"
        r = client.post("/register", json={"name": name, "email": email, "password": "password123"})
        assert r.status_code == 201, r.text
        token = client.post("/login", json={"email": email, "password": "password123"}).json()["access_token"]
        return {"Authorization": f"Bearer {token}"}
    return make


FILE_A = """@prefix skos: <http://www.w3.org/2004/02/skos/core#> .
@prefix a: <http://a.example/> .
a:scheme a skos:ConceptScheme ; skos:prefLabel "Animals A"@en ; skos:hasTopConcept a:animal .
a:animal a skos:Concept ; skos:prefLabel "Animal"@en ; skos:topConceptOf a:scheme .
a:mammal a skos:Concept ; skos:prefLabel "Mammal"@en ; skos:broader a:animal ;
    skos:definition "A warm-blooded vertebrate animal with hair or fur."@en .
a:dog a skos:Concept ; skos:prefLabel "Dog"@en ; skos:altLabel "Domestic dog"@en ; skos:broader a:mammal .
a:cat a skos:Concept ; skos:prefLabel "Cat"@en ; skos:broader a:mammal .
a:bird a skos:Concept ; skos:prefLabel "Bird"@en ; skos:broader a:animal .
a:eagle a skos:Concept ; skos:prefLabel "Eagle"@en ; skos:broader a:bird .
"""

FILE_B = """@prefix skos: <http://www.w3.org/2004/02/skos/core#> .
@prefix b: <http://b.example/> .
b:scheme a skos:ConceptScheme ; skos:prefLabel "Animals B"@en .
b:animals a skos:Concept ; skos:prefLabel "Animals"@en ; skos:topConceptOf b:scheme .
b:mammals a skos:Concept ; skos:prefLabel "Mammals"@en ; skos:broader b:animals ;
    skos:definition "Warm-blooded vertebrate animals that have hair or fur."@en .
b:dog a skos:Concept ; skos:prefLabel "Domestic dog"@en ; skos:broader b:mammals .
b:cat a skos:Concept ; skos:prefLabel "Cat"@en ; skos:broader b:mammals .
b:birds a skos:Concept ; skos:prefLabel "Birds"@en ; skos:broader b:animals .
b:eagle a skos:Concept ; skos:prefLabel "Eagel"@en ; skos:broader b:birds .
"""


@pytest.fixture
def project(client, make_user):
    """A user with a parsed two-file project. Returns (headers, project_id, file ids)."""
    h = make_user()
    ids = []
    for name, body in (("a.ttl", FILE_A), ("b.ttl", FILE_B)):
        r = client.post("/files/upload", headers=h, files={"uploaded_file": (name, body.encode(), "text/turtle")})
        assert r.status_code == 201, r.text
        fid = r.json()["id"]
        r = client.post(f"/files/{fid}/parse", headers=h)
        assert r.status_code == 200, r.text
        ids.append(fid)
    r = client.post("/projects/", headers=h, json={"name": "Animals", "file1_id": ids[0], "file2_id": ids[1]})
    assert r.status_code == 201, r.text
    return h, r.json()["project_id"], ids
