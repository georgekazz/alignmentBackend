# AlignMe API

FastAPI backend of AlignMe: upload two SKOS / RDFS / OWL vocabularies, find matching
concepts between them, and curate the resulting links collaboratively. The web frontend
is the Laravel app in `../AlignMe`.

## Run locally

```bash
python -m venv venv
venv\Scripts\activate            # Linux/macOS: source venv/bin/activate
pip install -r requirements-dev.txt
copy .env.example .env           # then edit DB_* and SECRET_KEY
uvicorn app.main:app --reload --port 8001
```

API docs: http://127.0.0.1:8001/docs. The frontend finds the API through `API_BASE_URL` in its `.env`.

On start-up the API creates missing tables and adds missing columns (it never changes or drops
existing ones), so databases created by older versions keep working.

## Tests

```bash
pytest                                  # API + matcher tests, sqlite, ~10 s
set ALIGNME_BENCH_SEMANTIC=1 && pytest  # also the hybrid accuracy benchmark (loads the language model)
```

`tests/test_benchmark.py` checks matching accuracy against a known correct answer: two
vocabularies derived from the UNESCO thesaurus in `app/uploads`, one with new URIs, typos,
shuffled words and synonyms. Current results (800 sampled concepts, threshold 0.6):

| method  | precision | recall | F1   | correct top suggestion |
|---------|-----------|--------|------|------------------------|
| lexical | 0.93      | 0.95   | 0.94 | 92 %                   |
| hybrid  | 0.94      | 0.96   | 0.95 | 93 %                   |

English vs French labels of the same thesaurus, where spelling cannot help: hybrid F1 0.88.

## Where files are kept

```
app/uploads/                         (UPLOAD_DIR)
  users/<user id>/<file id>/
      thesaurus.rdf                  the upload, under its original name
      triples.nt                     the parsed copy every endpoint reads
  projects/<project id>/
      project.json                   name, owner, sharing and the paths of its two files
      suggestions/                   saved matching results
  tmp/                               uploads still being received
```

A file belongs to the user who uploaded it and can be used in many projects, so the project
folder records where its files are (`project.json`) instead of holding copies. Deleting a file
or a project deletes its folder. The database stores paths relative to `UPLOAD_DIR` with `/`,
so the same database works on Windows and in Docker.

Uploads from older versions (all in one folder) keep working. To move them into this layout:

```bash
python -m app.storage            # shows what would happen, changes nothing
python -m app.storage --apply    # moves the files and updates the database
```

It only moves files inside `UPLOAD_DIR`, can be run again safely, and lists files that no
project or file uses any more for you to delete by hand.

## Layout

```
app/
  main.py         app, CORS, routers, /health
  config.py       settings from the environment (.env)
  database.py     engine, session, schema upgrade
  models.py       ORM models (mirroring the Laravel migrations)
  schemas.py      request / response bodies
  auth.py         bcrypt passwords, JWT tokens, current user
  access.py       who may see / change files, projects and links
  rdf_utils.py    parsing, graph cache, labels, concept hierarchy
  storage.py      folders for users' files and projects; migration of old uploads
  matcher.py      the matching algorithm (no web dependencies)
  alignment.py    matcher cache, language model, link-type helpers
  routers/        auth, files, projects, links (+votes, export), alignment
tests/
```

## How matching works

For every pair of concepts (file 1 x file 2) the matcher computes:

* **lexical**: Jaro-Winkler, word-set and character-bigram similarity of all labels in a shared
  language (accents, case and Greek final sigma are normalised), identical `skos:notation`
* **semantic**: cosine similarity of multilingual sentence embeddings
  (`paraphrase-multilingual-MiniLM-L12-v2`) of labels, of label + alt labels + definition,
  and of definitions; TF-IDF overlap of definitions
* **structural**: the share of aligned parents, children, siblings and ancestors, depth and
  subtree size, refined over a few rounds of propagation (similarity flooding)

Scores are weighted averages over the signals available for that pair. In hybrid mode, where
labels share a language, the stronger of the lexical and semantic evidence counts most (a typo
ruins an embedding, a synonym ruins the spelling). Identical preferred labels and mappings
already declared in the data are boosted. A global one-to-one alignment is computed with the
Hungarian algorithm, and each pair gets a predicted SKOS relation (exact / close / broad /
narrow / related) with the reasons.

`/match-config` lists the signals and default weights; every matching endpoint accepts a
`weights` JSON to override them.

## Main endpoints

| | |
|---|---|
| `POST /register`, `POST /login`, `GET /me` | accounts and tokens |
| `POST /files/upload`, `POST /files/{id}/parse`, `PATCH /files/{id}` | upload, parse, make public |
| `GET /files/{id}/skos`, `/skos-tree`, `/graph` | browse a vocabulary |
| `POST /projects/`, `PATCH /projects/{id}` | create, rename, share (`public: true`) |
| `GET /projects/shared` | projects other users share |
| `GET /projects/{id}/suggestions?node_uri=` | best matches for one concept |
| `GET /projects/{id}/alignment` | one-to-one alignment of the whole project |
| `GET /projects/{id}/compare?source=&target=` | how the matcher rates one pair |
| `POST /projects/{id}/alignment/accept` | create links for the alignment |
| `POST /projects/{id}/alignment/evaluate` | precision / recall / F1 against reference pairs |
| `POST /links/`, `POST /links/{id}/vote`, `GET /links-vote` | links and votes |
| `GET /projects/{id}/export?format=turtle&with_metadata=true` | the alignment as RDF |

## Docker

```bash
echo SECRET_KEY=<long random value> > .env
docker compose up -d --build
```

The image uses the CPU build of torch and downloads the language model at build time. It runs
one worker on purpose: every worker would load its own copy of the model and compute the same
matches again. Uploads are kept in the `uploads_data` volume.
