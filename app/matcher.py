"""Concept matcher for two SKOS / RDFS / OWL vocabularies.

Every concept of file 1 is scored against every concept of file 2 with several signals:

* lexical     - spelling and word overlap of labels in the same language, notation codes
* semantic    - multilingual sentence embeddings of labels, concept text and definitions,
                TF-IDF overlap of definitions
* structural  - how well the parents, children, siblings and ancestors of the two concepts
                are aligned with each other (similarity flooding style propagation)

The scores are combined per pair (only signals available for that pair count), refined by
propagation over the hierarchy, and finally a global one-to-one alignment is computed with
the Hungarian algorithm. For a pair the matcher also predicts a SKOS mapping relation.

The module only depends on rdflib / numpy / rapidfuzz (scipy and scikit-learn are optional)
so it can be tested without the web application.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Set, Tuple

import numpy as np
from rapidfuzz import fuzz, process
from rapidfuzz.distance import JaroWinkler
from rdflib import Graph, Literal, URIRef
from rdflib.namespace import OWL, RDF, RDFS, SKOS

try:
    from scipy.optimize import linear_sum_assignment
except Exception:  # pragma: no cover - scipy is in requirements
    linear_sum_assignment = None
try:
    from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
except Exception:  # pragma: no cover
    CountVectorizer = TfidfVectorizer = None


# --------------------------------------------------------------------------- text
_GREEK = re.compile(r"[Ͱ-Ͽἀ-῿]")
_STOP = {
    "en": set("a an and the of for in on at to by with or from as is are be".split()),
    "el": set("ο η το οι τα του της των τον την και με σε για από που να θα ή ένα μια μία στο στη στην στον στα στις".split()),
}


def strip_accents(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")


def normalize(text: str) -> str:
    s = strip_accents(str(text).lower()).replace("ς", "σ")
    s = re.sub(r"[^\w\s]", " ", s)
    return re.sub(r"[_\s]+", " ", s).strip()


def tokens(text: str, lang: str = "") -> List[str]:
    stop = _STOP.get(lang, set())
    return [t for t in normalize(text).split() if t not in stop]


def guess_lang(text: str, lang: Optional[str]) -> str:
    if lang:
        return lang.split("-")[0].lower()
    return "el" if _GREEK.search(text) else "en"


def script_of(text: str) -> str:
    return "greek" if _GREEK.search(text) else "latin"


def readable_local_name(uri: str) -> Optional[str]:
    """A label made from the URI's last segment when it is made of words
    (MaterialsHandling, materials_handling), not when it is an opaque id (c_1234, uuid)."""
    tail = re.split(r"[#/]", str(uri).rstrip("/#"))[-1]
    if not re.search(r"[^\W\d_]{3,}", tail) or re.fullmatch(r"[0-9a-fA-F-]{8,}", tail):
        return None
    words = re.sub(r"([a-z])([A-Z])", r"\1 \2", tail)
    words = re.sub(r"[_\-.]+", " ", words).strip()
    letters = sum(c.isalpha() for c in words)
    return words if letters >= 0.6 * len(words.replace(" ", "")) else None


class MatchTooLarge(ValueError):
    """The two vocabularies are too big for the in-memory matrices."""


# --------------------------------------------------------------------------- concepts
LABEL_PROPS = (SKOS.prefLabel, SKOS.altLabel, SKOS.hiddenLabel, RDFS.label)
HIERARCHY_PROPS = (SKOS.broader, SKOS.narrower, RDFS.subClassOf)
MAPPING_PROPS = {
    SKOS.exactMatch: "exactMatch",
    SKOS.closeMatch: "closeMatch",
    SKOS.broadMatch: "broadMatch",
    SKOS.narrowMatch: "narrowMatch",
    SKOS.relatedMatch: "relatedMatch",
}
INVERSE_RELATION = {"broadMatch": "narrowMatch", "narrowMatch": "broadMatch"}
# Things that have labels but are not concepts to align.
NON_CONCEPT_TYPES = (
    SKOS.ConceptScheme, SKOS.Collection, SKOS.OrderedCollection, OWL.Ontology,
    RDF.Property, OWL.ObjectProperty, OWL.DatatypeProperty, OWL.AnnotationProperty,
    OWL.TransitiveProperty, OWL.SymmetricProperty, OWL.FunctionalProperty,
)


def concept_subjects(g: Graph) -> Set[URIRef]:
    """URIs that count as concepts: labelled or part of the hierarchy, minus schemes and properties."""
    excluded = {s for t in NON_CONCEPT_TYPES for s in g.subjects(RDF.type, t)}
    out: Set[URIRef] = set()
    for prop in LABEL_PROPS:
        out.update(s for s in g.subjects(prop, None) if isinstance(s, URIRef))
    for prop in HIERARCHY_PROPS:
        for s, _, o in g.triples((None, prop, None)):
            out.update(x for x in (s, o) if isinstance(x, URIRef))
    return out - excluded


@dataclass
class Concept:
    uri: URIRef
    pref: str = ""
    labels: List[Tuple[str, str]] = field(default_factory=list)  # (text, language)
    pref_norm: Set[str] = field(default_factory=set)
    definition: str = ""
    notation: str = ""
    parents: Set[URIRef] = field(default_factory=set)
    children: Set[URIRef] = field(default_factory=set)
    related: Set[URIRef] = field(default_factory=set)
    ancestors: Set[URIRef] = field(default_factory=set)
    depth: int = 0
    subtree: int = 1
    mappings: Dict[URIRef, str] = field(default_factory=dict)

    def labels_for(self, lang: str) -> List[str]:
        return [t for t, l in self.labels if l == lang]

    @property
    def langs(self) -> Set[str]:
        return {l for _, l in self.labels}

    @property
    def all_label_text(self) -> List[str]:
        return [t for t, _ in self.labels]


def _lang_of(o: Any, text: str) -> str:
    return guess_lang(text, o.language if isinstance(o, Literal) else None)


class ConceptIndex:
    def __init__(self, g: Graph, preferred_lang: str = "el"):
        self.g = g
        self.preferred_lang = preferred_lang
        self.concepts: Dict[URIRef, Concept] = {}
        self._build()
        self.uris: List[URIRef] = sorted(self.concepts, key=str)  # deterministic order
        self.pos: Dict[URIRef, int] = {u: i for i, u in enumerate(self.uris)}
        self._siblings: Dict[URIRef, Set[URIRef]] = {}

    def _build(self) -> None:
        g = self.g
        for s in concept_subjects(g):
            c = Concept(uri=s)
            for prop in LABEL_PROPS:
                for o in g.objects(s, prop):
                    text = str(o).strip()
                    if not text or text.startswith("http"):
                        continue
                    pair = (text, _lang_of(o, text))
                    if pair not in c.labels:
                        c.labels.append(pair)
            if not c.labels:
                name = readable_local_name(str(s))
                if not name:
                    continue
                c.labels.append((name, guess_lang(name, None)))
            prefs = [(str(o).strip(), _lang_of(o, str(o))) for o in g.objects(s, SKOS.prefLabel) if str(o).strip()]
            prefs.sort()
            c.pref = next((t for t, l in prefs if l == self.preferred_lang),
                          next((t for t, l in prefs if l == "en"), prefs[0][0] if prefs else c.labels[0][0]))
            # no skos:prefLabel (plain RDFS/OWL file): rdfs:label plays that role
            pref_texts = [t for t, _ in prefs] or [str(o) for o in g.objects(s, RDFS.label)] or [c.labels[0][0]]
            c.pref_norm = {normalize(t) for t in pref_texts} - {""}
            for prop in (SKOS.definition, SKOS.scopeNote, RDFS.comment):
                v = g.value(s, prop)
                if v:
                    c.definition = str(v)
                    break
            v = g.value(s, SKOS.notation)
            c.notation = normalize(str(v)) if v else ""
            for prop in (SKOS.broader, RDFS.subClassOf):
                c.parents.update(o for o in g.objects(s, prop) if isinstance(o, URIRef))
            c.parents.update(x for x in g.subjects(SKOS.narrower, s) if isinstance(x, URIRef))
            c.related.update(o for o in g.objects(s, SKOS.related) if isinstance(o, URIRef))
            c.related.update(x for x in g.subjects(SKOS.related, s) if isinstance(x, URIRef))
            for prop, name in MAPPING_PROPS.items():
                for o in g.objects(s, prop):
                    if isinstance(o, URIRef):
                        c.mappings[o] = name
            self.concepts[s] = c

        for c in self.concepts.values():
            c.parents = {p for p in c.parents if p in self.concepts and p != c.uri}
            c.related = {r for r in c.related if r in self.concepts and r != c.uri}
            for p in c.parents:
                self.concepts[p].children.add(c.uri)
        for c in self.concepts.values():
            c.ancestors = self._ancestors(c.uri)
            c.depth = self._depth(c.uri)
        for d in self.concepts.values():  # subtree size = 1 + number of descendants
            for a in d.ancestors:
                self.concepts[a].subtree += 1

    def _ancestors(self, uri: URIRef) -> Set[URIRef]:
        seen: Set[URIRef] = set()
        stack = list(self.concepts[uri].parents)
        while stack:
            p = stack.pop()
            if p in seen or p == uri:
                continue
            seen.add(p)
            stack.extend(self.concepts[p].parents)
        return seen

    def _depth(self, uri: URIRef) -> int:
        """Length of the shortest path to a root (number of ancestors overcounts in poly-hierarchies)."""
        depth, frontier, seen = 0, {uri}, {uri}
        while True:
            if any(not self.concepts[u].parents for u in frontier):
                return depth
            nxt = {p for u in frontier for p in self.concepts[u].parents} - seen
            if not nxt:  # only cycles above
                return depth
            seen |= nxt
            frontier, depth = nxt, depth + 1

    def siblings(self, uri: URIRef) -> Set[URIRef]:
        s = self._siblings.get(uri)
        if s is None:
            s = set()
            for p in self.concepts[uri].parents:
                s |= self.concepts[p].children
            s.discard(uri)
            self._siblings[uri] = s
        return s

    def concept_text(self, uri: URIRef, with_context: bool = False) -> str:
        c = self.concepts[uri]
        parts = [c.pref]
        alts = [t for t in c.all_label_text if t != c.pref][:3]
        if alts:
            parts.append("also: " + ", ".join(alts))
        if c.definition:
            parts.append(c.definition[:400])
        if with_context:
            ps = [self.concepts[p].pref for p in sorted(c.parents, key=str)[:2]]
            if ps:
                parts.append("part of: " + ", ".join(ps))
            cs = [self.concepts[x].pref for x in sorted(c.children, key=str)[:3]]
            if cs:
                parts.append("includes: " + ", ".join(cs))
        return ". ".join(parts)


# --------------------------------------------------------------------------- config
DEFAULT_WEIGHTS: Dict[str, float] = {
    # lexical
    "exact": 0.0,
    "jaro_winkler": 0.12,
    "token_set": 0.13,
    "dice": 0.05,
    "notation": 0.05,
    # semantic
    "label_embedding": 0.15,
    "concept_embedding": 0.15,
    "definition_embedding": 0.10,
    "definition_tfidf": 0.05,
    # structural
    "parent": 0.07,
    "child": 0.05,
    "sibling": 0.03,
    "ancestor_path": 0.03,
    "depth": 0.01,
    "subtree": 0.01,
}

SIGNAL_GROUPS = {
    "lexical": ["jaro_winkler", "token_set", "dice", "notation"],
    "semantic": ["label_embedding", "concept_embedding", "definition_embedding", "definition_tfidf"],
    "structural": ["parent", "child", "sibling", "ancestor_path", "depth", "subtree"],
}

SIGNAL_DESCRIPTIONS = {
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

RELATIONS = ("exactMatch", "closeMatch", "broadMatch", "narrowMatch", "relatedMatch")


@dataclass
class MatchConfig:
    method: str = "hybrid"                 # lexical | semantic | hybrid
    weights: Dict[str, float] = field(default_factory=lambda: dict(DEFAULT_WEIGHTS))
    candidate_floor: float = 0.35          # pairs below this never get structural signals
    candidate_top_k: int = 15              # ... and only each concept's best k candidates do
    structural_threshold: float = 0.6      # a neighbour counts as aligned above this score
    propagation_iterations: int = 2        # 0 = labels/meaning only, no hierarchy
    propagation_alpha: float = 0.7
    use_context: bool = False              # add parent/child labels to the concept text
    existing_mapping_prior: float = 0.9    # score of mappings already declared in the data
    preferred_lang: str = "el"
    max_cells: int = 25_000_000            # n * m limit for the dense matrices
    block_cells: int = 4_000_000           # label-level matrices are computed in blocks of this size


# --------------------------------------------------------------------------- helpers
def _concept_max(row_ids: List[int], col_ids: List[int], n: int, m: int,
                 block: Callable[[int, int], np.ndarray], block_cells: int) -> Tuple[np.ndarray, np.ndarray]:
    """Reduce a label x label similarity to concept x concept by taking the max over the
    labels of each concept. `row_ids` / `col_ids` give the concept of every label and are
    sorted, so each concept's labels are contiguous. `block(a, b)` returns the similarity of
    labels a..b of side 1 with all labels of side 2; it is called in slices so the full
    label matrix never has to fit in memory."""
    out = np.zeros((n, m), np.float32)
    avail = np.zeros((n, m), bool)
    if not row_ids or not col_ids:
        return out, avail
    rows, cols = np.asarray(row_ids), np.asarray(col_ids)
    cc, cstart = np.unique(cols, return_index=True)
    step = max(1, block_cells // len(cols))
    a, total = 0, len(rows)
    while a < total:
        b = min(total, a + step)
        while b < total and rows[b] == rows[b - 1]:  # keep one concept's labels in one block
            b += 1
        x = np.maximum.reduceat(np.asarray(block(a, b), dtype=np.float32), cstart, axis=1)
        rc, rstart = np.unique(rows[a:b], return_index=True)
        out[np.ix_(rc, cc)] = np.maximum.reduceat(x, rstart, axis=0)
        avail[np.ix_(rc, cc)] = True
        a = b
    return out, avail


def _top_k_mask(score: np.ndarray, k: int) -> np.ndarray:
    n, m = score.shape
    mask = np.zeros((n, m), bool)
    if n == 0 or m == 0:
        return mask
    kr, kc = min(k, m), min(k, n)
    idx = np.argpartition(-score, kr - 1, axis=1)[:, :kr]
    mask[np.arange(n)[:, None], idx] = True
    idx = np.argpartition(-score, kc - 1, axis=0)[:kc, :]
    mask[idx, np.arange(m)[None, :]] = True
    return mask


def _dice_block(xa, xb, na: np.ndarray, nb: np.ndarray) -> np.ndarray:
    inter = (xa @ xb.T).toarray().astype(np.float32)
    den = na[:, None] + nb[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(den > 0, 2.0 * inter / den, 0.0)
    return out.astype(np.float32)


def _bigrams(s: str) -> Set[str]:
    return {s[i:i + 2] for i in range(len(s) - 1)}


def _dice_slow(a: List[str], b: List[str]) -> np.ndarray:
    A, B = [_bigrams(x) for x in a], [_bigrams(x) for x in b]
    out = np.zeros((len(a), len(b)), np.float32)
    for i, x in enumerate(A):
        for j, y in enumerate(B):
            if x and y:
                out[i, j] = 2 * len(x & y) / (len(x) + len(y))
    return out


# --------------------------------------------------------------------------- matcher
class Matcher:
    def __init__(self, g1: Graph, g2: Graph, config: MatchConfig, model=None):
        self.cfg = config
        self.model = model
        self.idx1 = ConceptIndex(g1, config.preferred_lang)
        self.idx2 = ConceptIndex(g2, config.preferred_lang)
        self.n, self.m = len(self.idx1.uris), len(self.idx2.uris)
        if self.n * self.m > config.max_cells:
            raise MatchTooLarge(
                f"These vocabularies are too large to match in memory ({self.n} x {self.m} concepts, "
                f"limit {config.max_cells:,} pairs). Split them by branch or raise the limit if the server has the RAM.")
        shape = (self.n, self.m)
        self.signals: Dict[str, np.ndarray] = {}
        self.available: Dict[str, np.ndarray] = {}
        self.exact = np.zeros(shape, bool)        # identical preferred labels
        self.alt_exact = np.zeros(shape, bool)    # some identical label, not both preferred
        self.same_lang_lexical = np.zeros(shape, bool)  # labels were compared within one language
        self.existing: Dict[Tuple[int, int], str] = {}
        self.score = np.zeros(shape, np.float32)
        self.assignment: Dict[int, int] = {}
        self.assignment_rev: Dict[int, int] = {}
        self._embed_cache: Dict[str, np.ndarray] = {}
        self.stats: Dict[str, Any] = {}
        self._reversed: Optional[Matcher] = None
        if self.n and self.m:
            self._run()

    # ------------------------------------------------------------------ pipeline
    def _run(self) -> None:
        cfg = self.cfg
        self._lexical()
        if cfg.method in ("semantic", "hybrid"):
            if self.model is not None:
                self._semantic()
            else:
                self.stats["semantic_note"] = "No embedding model loaded; semantic signals were skipped."
        self._tfidf()
        base = self._aggregate(structural=False)
        self.score = base.copy()
        cand = (base >= cfg.candidate_floor) & _top_k_mask(base, cfg.candidate_top_k)
        cand |= self.exact | self.alt_exact
        self.stats["candidate_pairs"] = int(cand.sum())
        for _ in range(max(0, cfg.propagation_iterations)):
            self._structural(cand)
            full = self._aggregate(structural=True)
            self.score = (cfg.propagation_alpha * full + (1 - cfg.propagation_alpha) * self.score).astype(np.float32)

        ex, al = self.exact, self.alt_exact
        self.score[ex] = 0.90 + 0.10 * self.score[ex]
        self.score[al] = np.maximum(self.score[al], 0.80 + 0.10 * self.score[al])
        self._apply_existing_mappings()
        self.score = np.clip(self.score, 0.0, 1.0)
        self._assign()

    def _label_groups(self) -> List[Tuple[str, str]]:
        langs1 = set().union(*(c.langs for c in self.idx1.concepts.values()))
        langs2 = set().union(*(c.langs for c in self.idx2.concepts.values()))
        shared = sorted(langs1 & langs2)
        if shared:
            return [("lang", l) for l in shared]
        # No common language tag. Strings are still comparable inside one alphabet
        # (fr "Agriculture" / en "Agriculture"), never across (Greek vs Latin is noise).
        sc1 = {script_of(t) for c in self.idx1.concepts.values() for t in c.all_label_text}
        sc2 = {script_of(t) for c in self.idx2.concepts.values() for t in c.all_label_text}
        groups = [("script", x) for x in sorted(sc1 & sc2)]
        self.stats["lexical_note"] = (
            "The files share no label language; labels were compared by alphabet only."
            if groups else
            "The files share no label language or alphabet, so spelling could not be compared. Use semantic or hybrid.")
        return groups

    def _lexical(self) -> None:
        n, m, cfg = self.n, self.m, self.cfg
        jw = np.zeros((n, m), np.float32)
        ts = np.zeros((n, m), np.float32)
        dc = np.zeros((n, m), np.float32)
        lex_avail = np.zeros((n, m), bool)

        def labels_in(c: Concept, group: Tuple[str, str]) -> List[str]:
            kind, value = group
            if kind == "lang":
                return c.labels_for(value)
            return [t for t in c.all_label_text if script_of(t) == value]

        def collect(idx: ConceptIndex, group) -> Tuple[List[int], List[str], List[bool]]:
            ids, texts, pref = [], [], []
            for i, u in enumerate(idx.uris):
                c = idx.concepts[u]
                for t in dict.fromkeys(normalize(x) for x in labels_in(c, group)):
                    if t:
                        ids.append(i); texts.append(t); pref.append(t in c.pref_norm)
            return ids, texts, pref

        for group in self._label_groups():
            rows, t1, p1 = collect(self.idx1, group)
            cols, t2, p2 = collect(self.idx2, group)
            if not t1 or not t2:
                continue
            for scorer, target, scale in ((JaroWinkler.similarity, jw, 1.0), (fuzz.token_set_ratio, ts, 100.0)):
                sim, avail = _concept_max(
                    rows, cols, n, m,
                    lambda a, b, s=scorer, k=scale: process.cdist(t1[a:b], t2, scorer=s, workers=-1, dtype=np.float32) / k,
                    cfg.block_cells)
                np.maximum(target, sim, out=target)
            dice, avail = _concept_max(rows, cols, n, m, self._dice_blocks(t1, t2), cfg.block_cells)
            np.maximum(dc, dice, out=dc)
            lex_avail |= avail
            if group[0] == "lang":
                self.same_lang_lexical |= avail

            # identical labels via a hash lookup instead of an n x m string comparison
            where2: Dict[str, List[Tuple[int, bool]]] = {}
            for j, t, p in zip(cols, t2, p2):
                where2.setdefault(t, []).append((j, p))
            for i, t, p in zip(rows, t1, p1):
                for j, q in where2.get(t, ()):
                    self.alt_exact[i, j] = True
                    if p and q:
                        self.exact[i, j] = True
        self.alt_exact &= ~self.exact

        for k, v in (("jaro_winkler", jw), ("token_set", ts), ("dice", dc)):
            self.signals[k], self.available[k] = v, lex_avail

        n1 = np.array([self.idx1.concepts[u].notation for u in self.idx1.uris], dtype=object)
        n2 = np.array([self.idx2.concepts[u].notation for u in self.idx2.uris], dtype=object)
        nt_avail = (n1 != "")[:, None] & (n2 != "")[None, :]
        nt = ((n1[:, None] == n2[None, :]) & nt_avail).astype(np.float32) if nt_avail.any() else np.zeros((n, m), np.float32)
        self.signals["notation"], self.available["notation"] = nt, nt_avail

    @staticmethod
    def _dice_blocks(a: List[str], b: List[str]) -> Callable[[int, int], np.ndarray]:
        A, B = [x.replace(" ", "") for x in a], [x.replace(" ", "") for x in b]
        try:
            vec = CountVectorizer(analyzer="char", ngram_range=(2, 2), binary=True, lowercase=False)
            X = vec.fit_transform(A + B).tocsr()
        except Exception:  # sklearn missing, or no string has two characters
            return lambda s, e: _dice_slow(A[s:e], B)
        xa, xb = X[: len(A)], X[len(A):]
        na = np.asarray(xa.sum(axis=1), dtype=np.float32).ravel()
        nb = np.asarray(xb.sum(axis=1), dtype=np.float32).ravel()
        return lambda s, e: _dice_block(xa[s:e], xb, na[s:e], nb)

    def _embed(self, texts: List[str]) -> np.ndarray:
        missing = [t for t in dict.fromkeys(texts) if t and t not in self._embed_cache]
        if missing:
            vecs = self.model.encode(missing, convert_to_numpy=True, normalize_embeddings=True,
                                     batch_size=64, show_progress_bar=False)
            for t, v in zip(missing, vecs):
                self._embed_cache[t] = np.asarray(v, dtype=np.float32)
        dim = next(iter(self._embed_cache.values())).shape[0] if self._embed_cache else 1
        zero = np.zeros(dim, np.float32)
        return np.stack([self._embed_cache[t] if t else zero for t in texts]) if texts else np.zeros((0, dim), np.float32)

    def _cosine(self, a: List[str], b: List[str]) -> np.ndarray:
        return np.clip(self._embed(a) @ self._embed(b).T, 0, 1).astype(np.float32)

    def _semantic(self) -> None:
        cfg, n, m = self.cfg, self.n, self.m
        rows, t1, cols, t2 = [], [], [], []
        for i, u in enumerate(self.idx1.uris):
            for t in dict.fromkeys(self.idx1.concepts[u].all_label_text):
                rows.append(i); t1.append(t)
        for j, u in enumerate(self.idx2.uris):
            for t in dict.fromkeys(self.idx2.concepts[u].all_label_text):
                cols.append(j); t2.append(t)
        e1, e2 = self._embed(t1), self._embed(t2)
        lab, _ = _concept_max(rows, cols, n, m, lambda a, b: e1[a:b] @ e2.T, cfg.block_cells)
        self.signals["label_embedding"] = np.clip(lab, 0, 1)
        self.available["label_embedding"] = np.ones((n, m), bool)

        c1 = [self.idx1.concept_text(u, cfg.use_context) for u in self.idx1.uris]
        c2 = [self.idx2.concept_text(u, cfg.use_context) for u in self.idx2.uris]
        self.signals["concept_embedding"] = self._cosine(c1, c2)
        self.available["concept_embedding"] = np.ones((n, m), bool)

        d1 = [self.idx1.concepts[u].definition for u in self.idx1.uris]
        d2 = [self.idx2.concepts[u].definition for u in self.idx2.uris]
        avail = np.array([bool(d) for d in d1])[:, None] & np.array([bool(d) for d in d2])[None, :]
        self.signals["definition_embedding"] = self._cosine(d1, d2) * avail if avail.any() else np.zeros((n, m), np.float32)
        self.available["definition_embedding"] = avail

    def _tfidf(self) -> None:
        d1 = [self.idx1.concepts[u].definition for u in self.idx1.uris]
        d2 = [self.idx2.concepts[u].definition for u in self.idx2.uris]
        avail = np.array([bool(d) for d in d1])[:, None] & np.array([bool(d) for d in d2])[None, :]
        out = np.zeros((self.n, self.m), np.float32)
        if TfidfVectorizer is not None and avail.any():
            try:
                vec = TfidfVectorizer(preprocessor=normalize, ngram_range=(1, 2), min_df=1)
                X = vec.fit_transform([d or " " for d in d1] + [d or " " for d in d2])
                out = (X[: self.n] @ X[self.n:].T).toarray().astype(np.float32) * avail
            except ValueError:  # empty vocabulary (definitions are only stop words / symbols)
                avail = np.zeros_like(avail)
        self.signals["definition_tfidf"], self.available["definition_tfidf"] = out, avail

    def _structural(self, cand: np.ndarray) -> None:
        cfg, n, m = self.cfg, self.n, self.m
        names = SIGNAL_GROUPS["structural"]
        sig = {k: np.zeros((n, m), np.float32) for k in names}
        avail = {k: np.zeros((n, m), bool) for k in names}
        S = self.score
        thr = cfg.structural_threshold
        row_has = S.max(axis=1) >= thr
        col_has = S.max(axis=0) >= thr
        pos1, pos2 = self.idx1.pos, self.idx2.pos

        # positions of the aligned neighbours of every concept, computed once per round
        def aligned(idx: ConceptIndex, pos, has, getter) -> Dict[URIRef, np.ndarray]:
            return {u: np.array([pos[x] for x in getter(u) if has[pos[x]]], dtype=np.intp) for u in idx.uris}

        rel1 = {
            "parent": aligned(self.idx1, pos1, row_has, lambda u: self.idx1.concepts[u].parents),
            "child": aligned(self.idx1, pos1, row_has, lambda u: self.idx1.concepts[u].children),
            "sibling": aligned(self.idx1, pos1, row_has, self.idx1.siblings),
            "ancestor_path": aligned(self.idx1, pos1, row_has, lambda u: self.idx1.concepts[u].ancestors),
        }
        rel2 = {
            "parent": aligned(self.idx2, pos2, col_has, lambda u: self.idx2.concepts[u].parents),
            "child": aligned(self.idx2, pos2, col_has, lambda u: self.idx2.concepts[u].children),
            "sibling": aligned(self.idx2, pos2, col_has, self.idx2.siblings),
            "ancestor_path": aligned(self.idx2, pos2, col_has, lambda u: self.idx2.concepts[u].ancestors),
        }

        def set_match(ia: np.ndarray, ib: np.ndarray) -> Tuple[float, bool]:
            if not len(ia) and not len(ib):
                return 0.0, False       # nothing aligned around either concept: no evidence
            if not len(ia) or not len(ib):
                return 0.0, True        # aligned neighbours on one side only: evidence against
            sub = S[np.ix_(ia, ib)]
            matched = int((sub.max(axis=1) >= thr).sum() + (sub.max(axis=0) >= thr).sum())
            return matched / (len(ia) + len(ib)), True

        max_depth = max(1, max((c.depth for c in self.idx1.concepts.values()), default=0),
                        max((c.depth for c in self.idx2.concepts.values()), default=0))
        u1s, u2s = self.idx1.uris, self.idx2.uris
        for i, j in zip(*np.nonzero(cand)):
            u1, u2 = u1s[i], u2s[j]
            for key in ("parent", "child", "sibling", "ancestor_path"):
                v, ok = set_match(rel1[key][u1], rel2[key][u2])
                sig[key][i, j], avail[key][i, j] = v, ok
            c1, c2 = self.idx1.concepts[u1], self.idx2.concepts[u2]
            if c1.depth or c2.depth:
                sig["depth"][i, j] = 1.0 - abs(c1.depth - c2.depth) / max_depth
                avail["depth"][i, j] = True
            if c1.subtree > 1 or c2.subtree > 1:
                sig["subtree"][i, j] = min(c1.subtree, c2.subtree) / max(c1.subtree, c2.subtree)
                avail["subtree"][i, j] = True
        self.signals.update(sig)
        self.available.update(avail)

    def _weighted(self, keys: List[str]) -> Tuple[np.ndarray, np.ndarray]:
        num = np.zeros((self.n, self.m), np.float32)
        den = np.zeros((self.n, self.m), np.float32)
        for k in keys:
            w = self.cfg.weights[k]
            av = self.available.get(k)
            if av is None:
                av = np.ones((self.n, self.m), bool)
            num += w * self.signals[k] * av
            den += w * av
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(den > 0, num / den, 0.0).astype(np.float32), den

    def _aggregate(self, structural: bool) -> np.ndarray:
        cfg = self.cfg
        active = [k for k, w in cfg.weights.items() if w > 0 and k in self.signals]
        lex = [k for k in active if k in SIGNAL_GROUPS["lexical"]]
        sem = [k for k in active if k in SIGNAL_GROUPS["semantic"]]
        st = [k for k in active if k in SIGNAL_GROUPS["structural"]] if structural else []
        if cfg.method == "lexical":
            sem = [k for k in sem if k == "definition_tfidf"]  # keyword overlap needs no model
        elif cfg.method == "semantic" and any(k != "definition_tfidf" for k in sem):
            lex = []

        L, dl = self._weighted(lex)
        Sm, ds = self._weighted(sem)
        # Label evidence. Averaging lexical and semantic scores lets one weak signal cancel a
        # strong one (a typo ruins the embedding, a synonym ruins the spelling), so where the
        # labels were compared within one language the stronger of the two counts most.
        # Across languages spelling is weak evidence and the plain weighted average is kept.
        with np.errstate(divide="ignore", invalid="ignore"):
            avg = np.where(dl + ds > 0, (L * dl + Sm * ds) / (dl + ds), 0.0)
        if cfg.method == "hybrid" and "label_embedding" in sem:
            mix = 0.6 * np.maximum(L, Sm) + 0.4 * (L + Sm) / 2
            label = np.where((dl > 0) & (ds > 0) & self.same_lang_lexical, mix, avg).astype(np.float32)
        else:
            label = avg.astype(np.float32)
        if not st:
            return label
        T, dt = self._weighted(st)
        dlab = dl + ds
        with np.errstate(divide="ignore", invalid="ignore"):
            out = np.where(dlab + dt > 0, (label * dlab + T * dt) / (dlab + dt), 0.0)
        return out.astype(np.float32)

    def _apply_existing_mappings(self) -> None:
        prior = self.cfg.existing_mapping_prior
        self.existing = {}
        for i, u in enumerate(self.idx1.uris):
            for tgt, rel in self.idx1.concepts[u].mappings.items():
                j = self.idx2.pos.get(tgt)
                if j is not None:
                    self.existing[(i, j)] = rel
                    self.score[i, j] = max(self.score[i, j], prior)
        for j, u in enumerate(self.idx2.uris):
            for tgt, rel in self.idx2.concepts[u].mappings.items():
                i = self.idx1.pos.get(tgt)
                if i is not None:
                    # declared as "file2 concept rel file1 concept": invert to read from file 1
                    self.existing.setdefault((i, j), INVERSE_RELATION.get(rel, rel))
                    self.score[i, j] = max(self.score[i, j], prior)

    def _assign(self) -> None:
        if linear_sum_assignment is not None:
            r, c = linear_sum_assignment(-self.score)
            pairs = list(zip(r.tolist(), c.tolist()))
        else:  # greedy fallback
            pairs, used_r, used_c = [], set(), set()
            for flat in np.argsort(-self.score, axis=None):
                i, j = divmod(int(flat), self.m)
                if i not in used_r and j not in used_c:
                    pairs.append((i, j)); used_r.add(i); used_c.add(j)
        self.assignment = {i: j for i, j in pairs if self.score[i, j] > 0}
        self.assignment_rev = {j: i for i, j in self.assignment.items()}

    # ------------------------------------------------------------------ results
    def _explain(self, i: int, j: int) -> Tuple[str, float, List[str]]:
        """Predict the SKOS mapping relation (read: file-1 concept <relation> file-2 concept)."""
        c1, c2 = self.idx1.concepts[self.idx1.uris[i]], self.idx2.concepts[self.idx2.uris[j]]
        s = float(self.score[i, j])
        sig = {k: float(v[i, j]) for k, v in self.signals.items() if self.available.get(k) is None or self.available[k][i, j]}
        if (i, j) in self.existing:
            return self.existing[(i, j)], 1.0, [f"already declared as skos:{self.existing[(i, j)]} in the data"]
        reasons: List[str] = []
        if self.exact[i, j]:
            reasons.append("identical label")
        elif self.alt_exact[i, j]:
            reasons.append("shares an alternative label")
        if sig.get("notation", 0) == 1:
            reasons.append("same notation code")
        if sig.get("label_embedding", 0) >= 0.85:
            reasons.append("labels mean the same thing")
        if sig.get("definition_embedding", 0) >= 0.7:
            reasons.append("definitions agree")
        if sig.get("parent", 0) >= self.cfg.structural_threshold:
            reasons.append("parents are aligned")
        if sig.get("child", 0) >= self.cfg.structural_threshold:
            reasons.append("children are aligned")
        if self.exact[i, j]:
            return "exactMatch", s, reasons

        S = self.score
        via_tgt_parent = max((float(S[i, self.idx2.pos[p]]) for p in c2.parents), default=0.0)
        via_src_parent = max((float(S[self.idx1.pos[p], j]) for p in c1.parents), default=0.0)
        t1 = set(tokens(c1.pref, guess_lang(c1.pref, None)))
        t2 = set(tokens(c2.pref, guess_lang(c2.pref, None)))
        if (via_tgt_parent >= 0.8 and via_tgt_parent >= s) or (t1 and t1 < t2):
            reasons.append("target is more specific than source")
            return "narrowMatch", s, reasons
        if (via_src_parent >= 0.8 and via_src_parent >= s) or (t2 and t2 < t1):
            reasons.append("target is broader than source")
            return "broadMatch", s, reasons
        if s >= 0.9:
            return "exactMatch", s, reasons
        if s >= 0.7:
            return "closeMatch", s, reasons
        if any(S[self.idx1.pos[r], j] >= 0.8 for r in c1.related):
            reasons.append("related to an aligned concept")
            return "relatedMatch", s, reasons
        return ("closeMatch" if s >= 0.5 else "uncertain"), s, reasons

    def pair_payload(self, i: int, j: int) -> Dict[str, Any]:
        c1 = self.idx1.concepts[self.idx1.uris[i]]
        c2 = self.idx2.concepts[self.idx2.uris[j]]
        rel, _, reasons = self._explain(i, j)
        taken_by = self.assignment_rev.get(j)
        if taken_by is not None and (taken_by == i or self.score[taken_by, j] <= self.score[i, j]):
            taken_by = None  # only warn when another source really fits this target better
        return {
            "node1": str(c1.uri),
            "label1": c1.pref,
            "node2": str(c2.uri),
            "label2": c2.pref,
            "all_labels": c2.all_label_text,
            "definition": c2.definition,
            "notation": c2.notation,
            "similarity": round(float(self.score[i, j]), 3),
            "is_exact_match": bool(self.exact[i, j]),
            "shares_label": bool(self.alt_exact[i, j]),
            "suggested_relation": rel,
            "reasons": reasons,
            "in_global_alignment": self.assignment.get(i) == j,
            "better_source_for_target": str(self.idx1.uris[taken_by]) if taken_by is not None else None,
            "scores": {k: round(float(v[i, j]), 3) for k, v in self.signals.items()
                       if self.available.get(k) is None or self.available[k][i, j]},
            "unavailable_signals": [k for k, av in self.available.items() if not av[i, j]],
        }

    def transposed(self) -> "Matcher":
        """The same result read from file 2's side (shares all matrices, no recomputation)."""
        if self._reversed is not None:
            return self._reversed
        t = object.__new__(Matcher)
        t.cfg, t.model = self.cfg, self.model
        t.idx1, t.idx2 = self.idx2, self.idx1
        t.n, t.m = self.m, self.n
        t.signals = {k: v.T for k, v in self.signals.items()}
        t.available = {k: v.T for k, v in self.available.items()}
        t.exact, t.alt_exact, t.score = self.exact.T, self.alt_exact.T, self.score.T
        t.same_lang_lexical = self.same_lang_lexical.T
        t.assignment, t.assignment_rev = dict(self.assignment_rev), dict(self.assignment)
        t.existing = {(j, i): INVERSE_RELATION.get(rel, rel) for (i, j), rel in self.existing.items()}
        t._embed_cache, t.stats = self._embed_cache, self.stats
        t._reversed = self
        self._reversed = t
        return t

    def suggestions_for(self, uri: URIRef, min_score: float, top_k: int) -> Dict[str, Any]:
        if uri not in self.idx1.pos:
            raise KeyError(uri)
        i = self.idx1.pos[uri]
        c1 = self.idx1.concepts[uri]
        row = self.score[i]
        order = np.argsort(-row, kind="stable")
        out = [self.pair_payload(i, int(j)) for j in order[:top_k] if row[j] >= min_score]
        out.sort(key=lambda x: (not x["is_exact_match"], -x["similarity"]))
        return {
            "node": str(uri),
            "source_label": c1.pref,
            "source_labels": c1.all_label_text,
            "source_definition": c1.definition,
            "source_depth": c1.depth,
            "global_match": str(self.idx2.uris[self.assignment[i]]) if i in self.assignment else None,
            "suggestions": out,
            "total_matches": int((row >= min_score).sum()),
            "exact_matches": int(self.exact[i].sum()),
        }

    def compare(self, uri1: URIRef, uri2: URIRef) -> Dict[str, Any]:
        i, j = self.idx1.pos.get(uri1), self.idx2.pos.get(uri2)
        if i is None or j is None:
            raise KeyError(uri1 if i is None else uri2)
        p = self.pair_payload(i, j)
        best = int(np.argmax(self.score[i]))
        p["rank"] = int((self.score[i] > self.score[i, j]).sum()) + 1
        p["best_for_source"] = None if best == j else {"node2": str(self.idx2.uris[best]),
                                                        "label2": self.idx2.concepts[self.idx2.uris[best]].pref,
                                                        "similarity": round(float(self.score[i, best]), 3)}
        return p

    def global_alignment(self, min_score: float) -> List[Dict[str, Any]]:
        pairs = sorted(self.assignment.items(), key=lambda kv: -self.score[kv[0], kv[1]])
        return [self.pair_payload(i, j) for i, j in pairs if self.score[i, j] >= min_score]

    def evaluate(self, reference: Iterable[Tuple[str, str]], min_score: float) -> Dict[str, Any]:
        """Precision / recall / F1 of the 1:1 alignment against reference pairs, given in
        either orientation. Pairs whose concepts are unknown to the matcher are reported."""
        ref: Set[Tuple[URIRef, URIRef]] = set()
        unknown: List[Tuple[str, str]] = []
        for a, b in reference:
            a, b = URIRef(a), URIRef(b)
            if a in self.idx1.pos and b in self.idx2.pos:
                ref.add((a, b))
            elif b in self.idx1.pos and a in self.idx2.pos:
                ref.add((b, a))
            else:
                unknown.append((str(a), str(b)))
        pred = {(self.idx1.uris[i], self.idx2.uris[j]) for i, j in self.assignment.items() if self.score[i, j] >= min_score}
        tp = len(ref & pred)
        precision = tp / len(pred) if pred else 0.0
        recall = tp / len(ref) if ref else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        return {
            "reference_pairs": len(ref), "predicted_pairs": len(pred), "true_positives": tp,
            "precision": round(precision, 3), "recall": round(recall, 3), "f1": round(f1, 3),
            "missed": [(str(a), str(b)) for a, b in sorted(ref - pred)[:50]],
            "wrong": [(str(a), str(b)) for a, b in sorted(pred - ref)[:50]],
            "unknown_reference_pairs": unknown[:50],
        }

    def summary(self) -> Dict[str, Any]:
        return {
            "concepts_file1": self.n, "concepts_file2": self.m,
            "signals": list(self.signals),
            "weights": self.cfg.weights,
            "aligned_pairs": len(self.assignment),
            "existing_mappings_found": len(self.existing),
            **self.stats,
        }
