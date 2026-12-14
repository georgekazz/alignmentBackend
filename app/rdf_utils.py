"""Reading uploaded RDF files and turning them into concept hierarchies for the UI."""
from __future__ import annotations

import os
import re
import shutil
import threading
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from fastapi import HTTPException
from rdflib import Graph, Literal, URIRef
from rdflib.namespace import RDF, RDFS, SKOS
from sqlalchemy.orm import Session

from app.config import settings
from app.matcher import NON_CONCEPT_TYPES
from app.models import File
from app.storage import legacy_triples_paths, resource_path, triples_path_for  # noqa: F401 (re-exported)

RDF_FORMATS = {
    ".rdf": "xml",
    ".owl": "xml",
    ".xml": "xml",
    ".ttl": "turtle",
    ".n3": "n3",
    ".nt": "nt",
    ".jsonld": "json-ld",
}

LABEL_PROPS = (SKOS.prefLabel, RDFS.label, SKOS.altLabel)
DEFINITION_PROPS = (SKOS.definition, SKOS.scopeNote, RDFS.comment)
MAPPING_PROPS = (SKOS.exactMatch, SKOS.closeMatch, SKOS.broadMatch, SKOS.narrowMatch, SKOS.relatedMatch)
DETAIL_PROPS = (SKOS.prefLabel, SKOS.altLabel, SKOS.hiddenLabel, SKOS.definition, SKOS.scopeNote,
                SKOS.example, SKOS.notation, SKOS.related, RDFS.comment)

os.makedirs(settings.upload_dir, exist_ok=True)


# --------------------------------------------------------------------------- paths
def safe_filename(name: str, max_len: int = 150) -> str:
    name = os.path.basename(name or "")
    name = "".join(c for c in name if c.isalnum() or c in ("-", "_", "."))
    base, ext = os.path.splitext(name)
    return (base[: max_len - len(ext)] + ext) or "file"


def rdf_format_for(filename: str) -> Optional[str]:
    return RDF_FORMATS.get(os.path.splitext(filename or "")[1].lower())


# --------------------------------------------------------------------------- graphs
_graph_cache: Dict[str, Tuple[float, Graph]] = {}
_graph_lock = threading.Lock()


def parse_source(path: str, fmt: str) -> Graph:
    g = Graph()
    g.parse(path, format=fmt)
    return g


def load_graph(path: str, fmt: str = "nt") -> Graph:
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail=f"Triples file not found: {os.path.basename(path)}. Parse the file again.")
    mtime = os.path.getmtime(path)
    with _graph_lock:
        cached = _graph_cache.get(path)
    if cached and cached[0] == mtime:
        return cached[1]
    g = parse_source(path, fmt)
    with _graph_lock:
        _graph_cache[path] = (mtime, g)
    return g


def forget_graph(path: str) -> None:
    with _graph_lock:
        _graph_cache.pop(path, None)


def ensure_triples(file: File, db: Session) -> str:
    """Path of the file's N-Triples, re-creating it from the original upload if needed."""
    path = triples_path_for(file)
    if os.path.exists(path):
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    by_id, by_name = legacy_triples_paths(file)  # parsed by an older version
    if os.path.isfile(by_id):
        os.replace(by_id, path)
        return path
    if os.path.isfile(by_name):
        shutil.copyfile(by_name, path)
        return path
    src, fmt = resource_path(file), rdf_format_for(file.filename)
    if not fmt or not os.path.exists(src):
        raise HTTPException(
            status_code=404,
            detail=f"The triples of '{file.filename}' are missing and the original upload was not found. Upload the file again.",
        )
    try:
        g = parse_source(src, fmt)
    except Exception as e:  # noqa: BLE001 - rdflib raises many exception types
        raise HTTPException(status_code=422, detail=f"Could not parse '{file.filename}': {e}")
    g.serialize(destination=path, format="nt", encoding="utf-8")
    file.parsed, file.status = True, "parsed"
    db.commit()
    return path


def load_parsed_graph(file: File, db: Session) -> Graph:
    return load_graph(ensure_triples(file, db), "nt")


# --------------------------------------------------------------------------- labels
def local_name(uri: str) -> str:
    tail = re.split(r"[#/]", str(uri).rstrip("/#"))[-1]
    return tail or str(uri)


def _lang_rank(lit: Any, lang: str) -> int:
    tag = (lit.language or "").lower() if isinstance(lit, Literal) else ""
    if tag.split("-")[0] == lang:
        return 0
    if tag.startswith("en"):
        return 1
    if not tag:
        return 2
    return 3


def get_primary_label(graph: Graph, uri: URIRef, lang: Optional[str] = None) -> Optional[str]:
    """Preferred label in the preferred language, then English, then untagged, then any.
    skos:prefLabel wins over rdfs:label over skos:altLabel. Deterministic across runs."""
    lang = (lang or settings.preferred_lang).lower()
    best: Optional[Tuple[Tuple[int, int, str], str]] = None
    for p_rank, prop in enumerate(LABEL_PROPS):
        for lit in graph.objects(uri, prop):
            text = str(lit).strip()
            if not text or text.startswith("http"):
                continue
            key = (p_rank, _lang_rank(lit, lang), text)
            if best is None or key < best[0]:
                best = (key, text)
        if best is not None and best[0][0] == p_rank:
            break  # a label from a higher-priority property was found
    return best[1] if best else None


def display_label(graph: Graph, uri: str) -> str:
    return get_primary_label(graph, URIRef(uri)) or re.sub(r"[_-]+", " ", local_name(uri))


def get_definition(graph: Graph, uri: URIRef) -> str:
    for prop in DEFINITION_PROPS:
        v = graph.value(uri, prop)
        if v:
            return str(v)
    return ""


def node_details_from_graph(graph: Graph, uri: URIRef) -> Dict[str, Any]:
    details: Dict[str, List[str]] = {}
    for _, p, o in graph.triples((uri, None, None)):
        details.setdefault(local_name(str(p)), []).append(str(o))
    return {k: (v[0] if len(set(v)) == 1 else sorted(set(v))) for k, v in details.items()}


def details_for(graph: Graph, uri: str) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for p in DETAIL_PROPS:
        values = sorted({str(o) for o in graph.objects(URIRef(uri), p)})
        if values:
            out[local_name(str(p))] = values if len(values) > 1 else values[0]
    return out


# --------------------------------------------------------------------------- hierarchy
class Hierarchy:
    """Concepts of one graph with their broader/narrower structure.

    A concept is any URI subject with a label that is not a scheme, ontology header or
    property, plus anything that takes part in skos:broader/narrower or rdfs:subClassOf.
    The matcher (app.matcher.ConceptIndex) uses the same definition, so every node shown
    in the UI can be matched.
    """

    def __init__(self, g: Graph):
        self.g = g
        excluded = {s for t in NON_CONCEPT_TYPES for s in g.subjects(RDF.type, t)}
        subjects: Set[URIRef] = set()
        for prop in LABEL_PROPS:
            subjects.update(s for s in g.subjects(prop, None) if isinstance(s, URIRef))
        for prop in (SKOS.broader, SKOS.narrower, RDFS.subClassOf):
            for s, _, o in g.triples((None, prop, None)):
                subjects.update(x for x in (s, o) if isinstance(x, URIRef))
        subjects -= excluded

        self.labels: Dict[str, str] = {str(s): display_label(g, str(s)) for s in subjects}
        self.parents: Dict[str, List[str]] = {u: [] for u in self.labels}
        self.children: Dict[str, List[str]] = {u: [] for u in self.labels}

        def edge(child: str, parent: str) -> None:
            if child != parent and child in self.labels and parent in self.labels and parent not in self.parents[child]:
                self.parents[child].append(parent)
                self.children[parent].append(child)

        for s, _, o in g.triples((None, SKOS.broader, None)):
            edge(str(s), str(o))
        for s, _, o in g.triples((None, RDFS.subClassOf, None)):
            edge(str(s), str(o))
        for s, _, o in g.triples((None, SKOS.narrower, None)):
            edge(str(o), str(s))
        for kids in self.children.values():
            kids.sort(key=self.sort_key)

        self.scheme_uri: Optional[str] = None
        self.scheme_label: Optional[str] = None
        for s in g.subjects(RDF.type, SKOS.ConceptScheme):
            self.scheme_uri, self.scheme_label = str(s), get_primary_label(g, s)
            break

    def __len__(self) -> int:
        return len(self.labels)

    def sort_key(self, uri: str) -> str:
        return self.labels[uri].lower()

    def roots(self) -> List[str]:
        declared: Set[str] = {str(o) for _, _, o in self.g.triples((None, SKOS.hasTopConcept, None))}
        declared |= {str(s) for s, _, _ in self.g.triples((None, SKOS.topConceptOf, None))}
        roots = {u for u in declared if u in self.labels}
        # concepts without parents that are not reachable from the declared top concepts
        roots |= {u for u, ps in self.parents.items() if not ps}
        if not roots and self.labels:  # everything is in a cycle: take the biggest parents
            roots = set(sorted(self.labels, key=lambda u: len(self.children[u]), reverse=True)[:20])
        return sorted(roots, key=self.sort_key)

    def tree(self, label_key: str = "name", with_details: bool = False, budget: int = 20000) -> List[Dict[str, Any]]:
        """Nested dicts for the UI. A concept with several parents appears under each of them;
        once `budget` nodes are emitted, repeats are shown without their subtree (`"repeat": true`)."""
        emitted: Set[str] = set()
        count = 0

        def build(uri: str, path: Set[str]) -> Dict[str, Any]:
            nonlocal count
            count += 1
            node: Dict[str, Any] = {label_key: self.labels[uri], "uri": uri, "children": []}
            if with_details:
                node["details"] = details_for(self.g, uri)
            if uri in path:
                node["cyclic"] = True
                return node
            if uri in emitted and count > budget:
                node["repeat"] = True
                node["child_count"] = len(self.children[uri])
                return node
            emitted.add(uri)
            path = path | {uri}
            node["children"] = [build(c, path) for c in self.children[uri]]
            return node

        return [build(u, set()) for u in self.roots()]


def project_tree(g: Graph) -> Dict[str, Any]:
    """A single root node for the project view."""
    h = Hierarchy(g)
    roots = h.tree("name")
    if h.scheme_label:
        return {"name": h.scheme_label, "uri": h.scheme_uri or "root", "children": roots, "scheme": True}
    if len(roots) == 1:
        return roots[0]
    return {"name": "Root", "uri": "root", "children": roots, "scheme": True}


def label_map(graphs: Iterable[Graph], uris: Iterable[str]) -> Dict[str, str]:
    graphs = list(graphs)
    out: Dict[str, str] = {}
    for u in set(uris):
        label = None
        for g in graphs:
            label = get_primary_label(g, URIRef(u))
            if label:
                break
        out[u] = label or re.sub(r"[_-]+", " ", local_name(u))
    return out
