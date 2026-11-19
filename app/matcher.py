from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

import numpy as np
from rapidfuzz import fuzz, process
from rapidfuzz.distance import JaroWinkler
from rdflib import Graph, Literal, URIRef
from rdflib.namespace import RDF, RDFS, SKOS

try:  
    from scipy.optimize import linear_sum_assignment
except Exception:  
    linear_sum_assignment = None
try:
    from sklearn.feature_extraction.text import TfidfVectorizer
except Exception:  
    TfidfVectorizer = None


_GREEK = re.compile(r"[\u0370-\u03ff\u1f00-\u1fff]")
_STOP = {
    "en": set("a an and the of for in on at to by with or from as is are be".split()),
    "el": set("ο η το οι τα του της των τον την και με σε για από που να θα ή ένα μια μία στο στη στην στον στα στις".split()),
}


def strip_accents(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")


def normalize(text: str) -> str:
    s = strip_accents(str(text).lower()).replace("ς", "σ")
    s = re.sub(r"[^\w\s]", " ", s)
    s = re.sub(r"[_\s]+", " ", s).strip()
    return s


def tokens(text: str, lang: str = "") -> List[str]:
    stop = _STOP.get(lang, set())
    return [t for t in normalize(text).split() if t not in stop]


def guess_lang(text: str, lang: Optional[str]) -> str:
    if lang:
        return lang.split("-")[0].lower()
    return "el" if _GREEK.search(text) else "en"


def script_of(text: str) -> str:
    return "greek" if _GREEK.search(text) else "latin"


class MatchTooLarge(ValueError):
    """The two vocabularies are too big for the in-memory matrices."""


# Concept index
LABEL_PROPS = (SKOS.prefLabel, SKOS.altLabel, SKOS.hiddenLabel, RDFS.label)
MAPPING_PROPS = {
    SKOS.exactMatch: "exactMatch",
    SKOS.closeMatch: "closeMatch",
    SKOS.broadMatch: "broadMatch",
    SKOS.narrowMatch: "narrowMatch",
    SKOS.relatedMatch: "relatedMatch",
}


@dataclass
class Concept:
    uri: URIRef
    pref: str = ""
    labels: List[Tuple[str, str]] = field(default_factory=list) 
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


class ConceptIndex:
    def __init__(self, g: Graph, preferred_lang: str = "el"):
        self.g = g
        self.preferred_lang = preferred_lang
        self.concepts: Dict[URIRef, Concept] = {}
        self._build()
        self.uris: List[URIRef] = list(self.concepts)
        self.pos: Dict[URIRef, int] = {u: i for i, u in enumerate(self.uris)}

    def _build(self) -> None:
        g = self.g
        for s in set(g.subjects()):
            if not isinstance(s, URIRef) or (s, RDF.type, SKOS.ConceptScheme) in g:
                continue
            c = Concept(uri=s)
            for prop in LABEL_PROPS:
                for o in g.objects(s, prop):
                    text = str(o).strip()
                    if not text or text.startswith("http"):
                        continue
                    lang = guess_lang(text, o.language if isinstance(o, Literal) else None)
                    pair = (text, lang)
                    if pair not in c.labels:
                        c.labels.append(pair)
            if not c.labels:
                continue
            prefs = [(str(o), guess_lang(str(o), o.language if isinstance(o, Literal) else None)) for o in g.objects(s, SKOS.prefLabel)]
            c.pref = next((t for t, l in prefs if l == self.preferred_lang), prefs[0][0] if prefs else c.labels[0][0])
            # no skos:prefLabel at all (plain RDFS/OWL file): rdfs:label plays that role
            pref_texts = [t for t, _ in prefs] or [str(o) for o in g.objects(s, RDFS.label)] or [c.pref]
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
            for prop, name in MAPPING_PROPS.items():
                for o in g.objects(s, prop):
                    c.mappings[o] = name
            self.concepts[s] = c

        for c in self.concepts.values():
            c.parents = {p for p in c.parents if p in self.concepts and p != c.uri}
            for p in c.parents:
                self.concepts[p].children.add(c.uri)
        for c in self.concepts.values():
            c.ancestors = self._ancestors(c.uri)
            c.depth = len(c.ancestors)
        # subtree size = 1 + number of descendants (one pass instead of concepts x concepts)
        for d in list(self.concepts.values()):
            for a in d.ancestors:
                self.concepts[a].subtree += 1

    def _ancestors(self, uri: URIRef) -> Set[URIRef]:
        seen: Set[URIRef] = set()
        stack = list(self.concepts[uri].parents)
        while stack:
            p = stack.pop()
            if p in seen:
                continue
            seen.add(p)
            stack.extend(self.concepts[p].parents)
        return seen

    def siblings(self, uri: URIRef) -> Set[URIRef]:
        c = self.concepts[uri]
        out: Set[URIRef] = set()
        for p in c.parents:
            out |= self.concepts[p].children
        out.discard(uri)
        return out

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


# Matcher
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


@dataclass
class MatchConfig:
    method: str = "hybrid"                 
    weights: Dict[str, float] = field(default_factory=lambda: dict(DEFAULT_WEIGHTS))
    candidate_floor: float = 0.35         
    structural_threshold: float = 0.6     
    propagation_iterations: int = 2       
    propagation_alpha: float = 0.7        
    use_context: bool = False
    existing_mapping_prior: float = 0.9    
    preferred_lang: str = "el"
    max_cells: int = 25_000_000            


class Matcher:
    def __init__(self, g1: Graph, g2: Graph, config: MatchConfig, model=None):
        self.cfg = config
        self.model = model
        self.idx1 = ConceptIndex(g1, config.preferred_lang)
        self.idx2 = ConceptIndex(g2, config.preferred_lang)
        self.n, self.m = len(self.idx1.uris), len(self.idx2.uris)
        self.signals: Dict[str, np.ndarray] = {}
        self.available: Dict[str, np.ndarray] = {}   
        if self.n * self.m > config.max_cells:
            raise MatchTooLarge(
                f"These vocabularies are too large to match in memory ({self.n} x {self.m} concepts, "
                f"limit {config.max_cells} pairs). Split them by branch or raise max_cells if the server has the RAM.")
        self.exact = np.zeros((self.n, self.m), dtype=bool)      
        self.alt_exact = np.zeros((self.n, self.m), dtype=bool)   
        self.existing: Dict[Tuple[int, int], str] = {}
        self.score = np.zeros((self.n, self.m), dtype=np.float32)
        self.assignment: Dict[int, int] = {}
        self.assignment_rev: Dict[int, int] = {}
        self._embed_cache: Dict[str, np.ndarray] = {}
        self.stats: Dict[str, Any] = {}
        if self.n and self.m:
            self._run()

    def _run(self) -> None:
        cfg = self.cfg
        self._lexical()
        if cfg.method in ("semantic", "hybrid") and self.model is not None:
            self._semantic()
        self._tfidf()
        base = self._aggregate(structural=False)
        self.score = base.copy()
        cand = base >= cfg.candidate_floor
        cand |= self.exact | self.alt_exact
        self.stats["candidate_pairs"] = int(cand.sum())
        for _ in range(max(0, cfg.propagation_iterations)):      # 0 = labels/meaning only, no hierarchy
            self._structural(cand)
            full = self._aggregate(structural=True)
            self.score = (cfg.propagation_alpha * full + (1 - cfg.propagation_alpha) * self.score).astype(np.float32)
       
        ex, al = self.exact, self.alt_exact
        self.score[ex] = 0.90 + 0.10 * self.score[ex]
        self.score[al] = np.maximum(self.score[al], 0.80 + 0.10 * self.score[al])
        self._apply_existing_mappings()
        self.score = np.clip(self.score, 0.0, 1.0)
        self._assign()

    def _lexical(self) -> None:
        n, m = self.n, self.m
        jw = np.zeros((n, m), np.float32)
        ts = np.zeros((n, m), np.float32)
        dc = np.zeros((n, m), np.float32)
        lex_avail = np.zeros((n, m), bool)

        langs = set()
        for c in self.idx1.concepts.values():
            langs |= c.langs
        langs2 = set()
        for c in self.idx2.concepts.values():
            langs2 |= c.langs
        shared = sorted(langs & langs2)
        if shared:
            groups = [("lang", l) for l in shared]
        else:
            # No common language tag. Strings are still comparable inside one alphabet
            # (fr "Agriculture" / en "Agriculture"), never across (Greek vs Latin is noise
            # that only drags the hybrid score down).
            sc1 = {script_of(t) for c in self.idx1.concepts.values() for t in c.all_label_text}
            sc2 = {script_of(t) for c in self.idx2.concepts.values() for t in c.all_label_text}
            groups = [("script", x) for x in sorted(sc1 & sc2)]
            self.stats["lexical_note"] = (
                "The files share no label language; labels were compared by alphabet only."
                if groups else
                "The files share no label language or alphabet, so label spelling could not be compared. Use semantic or hybrid.")

        def labels_in(c: Concept, group: Tuple[str, str]) -> List[str]:
            kind, value = group
            if kind == "lang":
                return c.labels_for(value)
            return [t for t in c.all_label_text if script_of(t) == value]

        for group in groups:
            rows, texts1, pref1 = [], [], []
            for i, u in enumerate(self.idx1.uris):
                c = self.idx1.concepts[u]
                for t in labels_in(c, group):
                    nt_ = normalize(t)
                    if nt_:
                        rows.append(i); texts1.append(nt_); pref1.append(nt_ in c.pref_norm)
            cols, texts2, pref2 = [], [], []
            for j, u in enumerate(self.idx2.uris):
                c = self.idx2.concepts[u]
                for t in labels_in(c, group):
                    nt_ = normalize(t)
                    if nt_:
                        cols.append(j); texts2.append(nt_); pref2.append(nt_ in c.pref_norm)
            if not texts1 or not texts2:
                continue
            rows_a, cols_a = np.array(rows), np.array(cols)
            pref2_a = np.array(pref2)
            m_jw = process.cdist(texts1, texts2, scorer=JaroWinkler.similarity, workers=-1)
            m_ts = process.cdist(texts1, texts2, scorer=fuzz.token_set_ratio, workers=-1) / 100.0
            m_dc = _dice_matrix(texts1, texts2)
            m_ex = (np.array(texts1)[:, None] == np.array(texts2)[None, :])
            # reduce label-level matrices to concept-level with max
            for a, i in enumerate(rows_a):
                np.maximum.at(jw[i], cols_a, m_jw[a])
                np.maximum.at(ts[i], cols_a, m_ts[a])
                np.maximum.at(dc[i], cols_a, m_dc[a])
                same = m_ex[a]
                self.alt_exact[i, cols_a[same]] = True
                if pref1[a]:
                    self.exact[i, cols_a[same & pref2_a]] = True
                lex_avail[i, cols_a] = True
        self.alt_exact &= ~self.exact

        self.signals["jaro_winkler"], self.available["jaro_winkler"] = jw, lex_avail
        self.signals["token_set"], self.available["token_set"] = ts, lex_avail
        self.signals["dice"], self.available["dice"] = dc, lex_avail

        nt = np.zeros((n, m), np.float32)
        nt_avail = np.zeros((n, m), bool)
        n1 = np.array([self.idx1.concepts[u].notation for u in self.idx1.uris], dtype=object)
        n2 = np.array([self.idx2.concepts[u].notation for u in self.idx2.uris], dtype=object)
        has1, has2 = n1 != "", n2 != ""
        if has1.any() and has2.any():
            nt_avail = has1[:, None] & has2[None, :]
            nt = ((n1[:, None] == n2[None, :]) & nt_avail).astype(np.float32)
        self.signals["notation"], self.available["notation"] = nt, nt_avail

    def _embed(self, texts: List[str]) -> np.ndarray:
        missing = [t for t in dict.fromkeys(texts) if t and t not in self._embed_cache]
        if missing:
            vecs = self.model.encode(missing, convert_to_numpy=True, normalize_embeddings=True, batch_size=64, show_progress_bar=False)
            for t, v in zip(missing, vecs):
                self._embed_cache[t] = v
        dim = next(iter(self._embed_cache.values())).shape[0] if self._embed_cache else 1
        return np.stack([self._embed_cache[t] if t else np.zeros(dim) for t in texts])

    def _semantic(self) -> None:
        cfg = self.cfg
        rows, t1 = [], []
        for i, u in enumerate(self.idx1.uris):
            for t in self.idx1.concepts[u].all_label_text:
                rows.append(i); t1.append(t)
        cols, t2 = [], []
        for j, u in enumerate(self.idx2.uris):
            for t in self.idx2.concepts[u].all_label_text:
                cols.append(j); t2.append(t)
        sim = self._embed(t1) @ self._embed(t2).T
        lab = np.zeros((self.n, self.m), np.float32)
        cols_a = np.array(cols)
        for a, i in enumerate(rows):
            np.maximum.at(lab[i], cols_a, sim[a])
        self.signals["label_embedding"] = np.clip(lab, 0, 1)
        self.available["label_embedding"] = np.ones((self.n, self.m), bool)

        # concept level
        c1 = [self.idx1.concept_text(u, cfg.use_context) for u in self.idx1.uris]
        c2 = [self.idx2.concept_text(u, cfg.use_context) for u in self.idx2.uris]
        self.signals["concept_embedding"] = np.clip(self._embed(c1) @ self._embed(c2).T, 0, 1).astype(np.float32)
        self.available["concept_embedding"] = np.ones((self.n, self.m), bool)

        # definition level
        d1 = [self.idx1.concepts[u].definition for u in self.idx1.uris]
        d2 = [self.idx2.concepts[u].definition for u in self.idx2.uris]
        has1, has2 = np.array([bool(d) for d in d1]), np.array([bool(d) for d in d2])
        avail = has1[:, None] & has2[None, :]
        if avail.any():
            self.signals["definition_embedding"] = np.clip(self._embed(d1) @ self._embed(d2).T, 0, 1).astype(np.float32) * avail
        else:
            self.signals["definition_embedding"] = np.zeros((self.n, self.m), np.float32)
        self.available["definition_embedding"] = avail

    def _tfidf(self) -> None:
        d1 = [self.idx1.concepts[u].definition for u in self.idx1.uris]
        d2 = [self.idx2.concepts[u].definition for u in self.idx2.uris]
        has1, has2 = np.array([bool(d) for d in d1]), np.array([bool(d) for d in d2])
        avail = has1[:, None] & has2[None, :]
        out = np.zeros((self.n, self.m), np.float32)
        if TfidfVectorizer is not None and avail.any():
            vec = TfidfVectorizer(preprocessor=normalize, ngram_range=(1, 2), min_df=1)
            X = vec.fit_transform([d or " " for d in d1] + [d or " " for d in d2])
            out = np.asarray((X[: self.n] @ X[self.n:].T).todense(), dtype=np.float32) * avail
        self.signals["definition_tfidf"], self.available["definition_tfidf"] = out, avail

    def _structural(self, cand: np.ndarray) -> None:
        cfg, n, m = self.cfg, self.n, self.m
        names = ["parent", "child", "sibling", "ancestor_path", "depth", "subtree"]
        sig = {k: np.zeros((n, m), np.float32) for k in names}
        avail = {k: np.zeros((n, m), bool) for k in names}
        S = self.score  # current pair scores (propagation)
        pos1, pos2 = self.idx1.pos, self.idx2.pos
        thr = cfg.structural_threshold

        row_has = S.max(axis=1) >= thr
        col_has = S.max(axis=0) >= thr

        def set_match(a: Set[URIRef], b: Set[URIRef]) -> Tuple[float, bool]:
            if not a or not b:
                return 0.0, False
            ia = [pos1[x] for x in a if x in pos1 and row_has[pos1[x]]]
            ib = [pos2[x] for x in b if x in pos2 and col_has[pos2[x]]]
            if not ia and not ib:
                return 0.0, False
            if not ia or not ib:
                return 0.0, True
            sub = S[np.ix_(ia, ib)]
            matched = (sub.max(axis=1) >= thr).sum() + (sub.max(axis=0) >= thr).sum()
            return float(matched / (len(ia) + len(ib))), True

        max_depth = max(1, max(max((c.depth for c in self.idx1.concepts.values()), default=0),
                               max((c.depth for c in self.idx2.concepts.values()), default=0)))
        for i, j in zip(*np.nonzero(cand)):
            c1 = self.idx1.concepts[self.idx1.uris[i]]
            c2 = self.idx2.concepts[self.idx2.uris[j]]
            for key, a, b in (("parent", c1.parents, c2.parents), ("child", c1.children, c2.children),
                              ("sibling", self.idx1.siblings(c1.uri), self.idx2.siblings(c2.uri)),
                              ("ancestor_path", c1.ancestors, c2.ancestors)):
                v, ok = set_match(a, b)
                sig[key][i, j], avail[key][i, j] = v, ok
            if c1.depth or c2.depth:
                sig["depth"][i, j] = 1.0 - abs(c1.depth - c2.depth) / max_depth
                avail["depth"][i, j] = True
            if c1.subtree > 1 or c2.subtree > 1:
                sig["subtree"][i, j] = min(c1.subtree, c2.subtree) / max(c1.subtree, c2.subtree)
                avail["subtree"][i, j] = True
        self.signals.update(sig)
        self.available.update(avail)

    def _aggregate(self, structural: bool) -> np.ndarray:
        cfg = self.cfg
        keys = [k for k, w in cfg.weights.items() if w > 0 and k in self.signals]
        if cfg.method == "lexical":
            keys = [k for k in keys if k not in SIGNAL_GROUPS["semantic"]]
        elif cfg.method == "semantic" and any(k in SIGNAL_GROUPS["semantic"] for k in keys):
            # without this, "semantic" used exactly the same signals as "hybrid"
            keys = [k for k in keys if k not in SIGNAL_GROUPS["lexical"]]
        if not structural:
            keys = [k for k in keys if k not in SIGNAL_GROUPS["structural"]]
        if not keys:
            return np.zeros((self.n, self.m), np.float32)
        num = np.zeros((self.n, self.m), np.float32)
        den = np.zeros((self.n, self.m), np.float32)
        for k in keys:
            w = cfg.weights[k]
            av = self.available.get(k, np.ones((self.n, self.m), bool))
            num += w * self.signals[k] * av
            den += w * av
        with np.errstate(divide="ignore", invalid="ignore"):
            out = np.where(den > 0, num / den, 0.0)
        return out.astype(np.float32)

    def _apply_existing_mappings(self) -> None:
        prior = self.cfg.existing_mapping_prior
        self.existing = {}
        for i, u in enumerate(self.idx1.uris):
            for tgt, rel in self.idx1.concepts[u].mappings.items():
                if tgt in self.idx2.pos:
                    j = self.idx2.pos[tgt]
                    self.existing[(i, j)] = rel
                    self.score[i, j] = max(self.score[i, j], prior)
        for j, u in enumerate(self.idx2.uris):
            for tgt, rel in self.idx2.concepts[u].mappings.items():
                if tgt in self.idx1.pos:
                    i = self.idx1.pos[tgt]
                    self.existing.setdefault((i, j), rel)
                    self.score[i, j] = max(self.score[i, j], prior)

    def _assign(self) -> None:
        if linear_sum_assignment is not None:
            r, c = linear_sum_assignment(-self.score)
            pairs = list(zip(r.tolist(), c.tolist()))
        else:  # greedy fallback
            pairs, used_r, used_c = [], set(), set()
            for i, j in np.dstack(np.unravel_index(np.argsort(-self.score, axis=None), self.score.shape))[0]:
                if i not in used_r and j not in used_c:
                    pairs.append((int(i), int(j))); used_r.add(i); used_c.add(j)
        self.assignment = {i: j for i, j in pairs if self.score[i, j] > 0}
        self.assignment_rev = {j: i for i, j in self.assignment.items()}

    def _explain(self, i: int, j: int) -> Tuple[str, float, List[str]]:
        """Predict SKOS mapping relation and give reasons."""
        c1, c2 = self.idx1.concepts[self.idx1.uris[i]], self.idx2.concepts[self.idx2.uris[j]]
        s = float(self.score[i, j])
        sig = {k: float(v[i, j]) for k, v in self.signals.items()}
        reasons: List[str] = []
        if (i, j) in self.existing:
            return self.existing[(i, j)], 1.0, [f"already declared as skos:{self.existing[(i, j)]} in the data"]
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
        via_tgt_parent = max((float(S[i, self.idx2.pos[p]]) for p in c2.parents if p in self.idx2.pos), default=0.0)
        via_src_parent = max((float(S[self.idx1.pos[p], j]) for p in c1.parents if p in self.idx1.pos), default=0.0)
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
        if any(S[self.idx1.pos[r], j] >= 0.8 for r in c1.related if r in self.idx1.pos):
            reasons.append("related to an aligned concept")
            return "relatedMatch", s, reasons
        return "closeMatch" if s >= 0.5 else "uncertain", s, reasons

    def _pair_payload(self, i: int, j: int) -> Dict[str, Any]:
        c2 = self.idx2.concepts[self.idx2.uris[j]]
        rel, conf, reasons = self._explain(i, j)
        taken_by = self.assignment_rev.get(j)
        if taken_by is not None and self.score[taken_by, j] <= self.score[i, j]:
            taken_by = None        # only warn when the other source really fits this target better
        return {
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
            "better_source_for_target": str(self.idx1.uris[taken_by]) if taken_by is not None and taken_by != i else None,
            "scores": {k: round(float(v[i, j]), 3) for k, v in self.signals.items() if self.available.get(k, np.ones_like(v, bool))[i, j]},
            "unavailable_signals": [k for k, av in self.available.items() if not av[i, j]],
        }

    def transposed(self) -> "Matcher":
        t = object.__new__(Matcher)
        t.cfg, t.model = self.cfg, self.model
        t.idx1, t.idx2 = self.idx2, self.idx1
        t.n, t.m = self.m, self.n
        t.signals = {k: v.T for k, v in self.signals.items()}
        t.available = {k: v.T for k, v in self.available.items()}
        t.exact, t.alt_exact, t.score = self.exact.T, self.alt_exact.T, self.score.T
        t.assignment, t.assignment_rev = dict(self.assignment_rev), dict(self.assignment)
        flip = {"broadMatch": "narrowMatch", "narrowMatch": "broadMatch"}
        t.existing = {(j, i): flip.get(rel, rel) for (i, j), rel in self.existing.items()}
        t._embed_cache, t.stats = self._embed_cache, self.stats
        return t

    def suggestions_for(self, uri: URIRef, min_score: float, top_k: int) -> Dict[str, Any]:
        if uri not in self.idx1.pos:
            raise KeyError(uri)
        i = self.idx1.pos[uri]
        c1 = self.idx1.concepts[uri]
        order = np.argsort(-self.score[i])
        out = [self._pair_payload(i, int(j)) for j in order if self.score[i, j] >= min_score][:top_k]
        out.sort(key=lambda x: (not x["is_exact_match"], -x["similarity"]))
        return {
            "node": str(uri),
            "source_labels": c1.all_label_text,
            "source_definition": c1.definition,
            "source_depth": c1.depth,
            "global_match": str(self.idx2.uris[self.assignment[i]]) if i in self.assignment else None,
            "suggestions": out,
            "total_matches": int((self.score[i] >= min_score).sum()),
            "exact_matches": int(self.exact[i].sum()),
        }

    def global_alignment(self, min_score: float) -> List[Dict[str, Any]]:
        rows = []
        for i, j in sorted(self.assignment.items(), key=lambda kv: -self.score[kv[0], kv[1]]):
            if self.score[i, j] < min_score:
                continue
            c1 = self.idx1.concepts[self.idx1.uris[i]]
            p = self._pair_payload(i, j)
            p.update({"node1": str(c1.uri), "label1": c1.pref})
            rows.append(p)
        return rows

    def evaluate(self, reference: Iterable[Tuple[str, str]], min_score: float) -> Dict[str, Any]:
        ref = {(URIRef(a), URIRef(b)) for a, b in reference}
        pred = {(self.idx1.uris[i], self.idx2.uris[j]) for i, j in self.assignment.items() if self.score[i, j] >= min_score}
        tp = len(ref & pred)
        precision = tp / len(pred) if pred else 0.0
        recall = tp / len(ref) if ref else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        return {
            "reference_pairs": len(ref), "predicted_pairs": len(pred), "true_positives": tp,
            "precision": round(precision, 3), "recall": round(recall, 3), "f1": round(f1, 3),
            "missed": [(str(a), str(b)) for a, b in list(ref - pred)[:50]],
            "wrong": [(str(a), str(b)) for a, b in list(pred - ref)[:50]],
        }

    def summary(self) -> Dict[str, Any]:
        return {
            "concepts_file1": self.n, "concepts_file2": self.m,
            "signals": list(self.signals),
            "weights": self.cfg.weights,
            "aligned_pairs": len(self.assignment),
            "existing_mappings_found": len(getattr(self, "existing", {})),
            **self.stats,
        }


def _dice_matrix(a: List[str], b: List[str]) -> np.ndarray:
    A, B = [x.replace(" ", "") for x in a], [x.replace(" ", "") for x in b]
    try:
        from sklearn.feature_extraction.text import CountVectorizer
        vec = CountVectorizer(analyzer="char", ngram_range=(2, 2), binary=True, lowercase=False)
        X = vec.fit_transform(A + B)
    except Exception:  # sklearn missing, or no string has two characters
        return _dice_matrix_slow(A, B)
    Xa, Xb = X[: len(A)], X[len(A):]
    inter = np.asarray((Xa @ Xb.T).todense(), dtype=np.float32)
    na = np.asarray(Xa.sum(axis=1), dtype=np.float32).ravel()
    nb = np.asarray(Xb.sum(axis=1), dtype=np.float32).ravel()
    den = na[:, None] + nb[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where((na[:, None] > 0) & (nb[None, :] > 0), 2.0 * inter / den, 0.0)
    return out.astype(np.float32)


def _dice_matrix_slow(a: List[str], b: List[str]) -> np.ndarray:
    def bg(s: str) -> Set[str]:
        return {s[i:i + 2] for i in range(len(s) - 1)}
    A, B = [bg(x) for x in a], [bg(x) for x in b]
    out = np.zeros((len(a), len(b)), np.float32)
    for i, x in enumerate(A):
        if not x:
            continue
        for j, y in enumerate(B):
            if y:
                out[i, j] = 2 * len(x & y) / (len(x) + len(y))
    return out