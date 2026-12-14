"""Accuracy regression test with a known correct answer.

Two vocabularies are derived from the UNESCO thesaurus in app/uploads: file 2 gets new URIs,
typos, shuffled words, upper case, synonyms swapped in as preferred labels and ~10% of the
concepts removed (on both sides). The true alignment is therefore known exactly.

The semantic/hybrid part needs the language model; run it with ALIGNME_BENCH_SEMANTIC=1.
"""
import glob
import os
import random

import pytest
from rdflib import Graph, Literal, URIRef
from rdflib.namespace import RDF, SKOS

from app.matcher import MatchConfig, Matcher

_UPLOADS = os.path.join(os.path.dirname(os.path.dirname(__file__)), "app", "uploads")
# wherever the upload lives (top level in older layouts, users/<id>/<file id>/ now)
SOURCE = next(iter(sorted(glob.glob(os.path.join(_UPLOADS, "**", "unesco6.rdf"), recursive=True))),
              os.path.join(_UPLOADS, "unesco6.rdf"))
pytestmark = pytest.mark.skipif(not os.path.exists(SOURCE), reason="UNESCO sample file not present")


def _typo(rng, w):
    if len(w) < 5:
        return w
    i = rng.randrange(1, len(w) - 1)
    op = rng.choice(("swap", "drop", "dup"))
    if op == "swap":
        return w[:i] + w[i + 1] + w[i] + w[i + 2:]
    return w[:i] + w[i + 1:] if op == "drop" else w[:i] + w[i] + w[i:]


def _perturb(rng, label):
    r, words = rng.random(), label.split()
    if r < 0.25 and len(words) > 1:
        rng.shuffle(words)
        return " ".join(words)
    if r < 0.5:
        return " ".join(_typo(rng, w) for w in words)
    return label.upper() if r < 0.6 else label


@pytest.fixture(scope="module")
def case():
    rng = random.Random(7)
    src = Graph().parse(SOURCE)
    concepts = sorted(src.subjects(RDF.type, SKOS.Concept), key=str)
    rng.shuffle(concepts)
    concepts = concepts[:800]

    def build(prefix, noisy):
        g, ids = Graph(), {}
        for n, c in enumerate(concepts):
            if rng.random() < 0.9:
                ids[c] = URIRef(f"{prefix}{n}")
        for c, u in ids.items():
            prefs = [o for o in src.objects(c, SKOS.prefLabel) if o.language == "en"]
            alts = [str(o) for o in src.objects(c, SKOS.altLabel) if o.language == "en"]
            if not prefs:
                continue
            pref = str(prefs[0])
            if noisy and alts and rng.random() < 0.3:
                pref, alts = alts[0], [pref] + alts[1:]
            g.add((u, RDF.type, SKOS.Concept))
            g.add((u, SKOS.prefLabel, Literal(_perturb(rng, pref) if noisy else pref, lang="en")))
            for a in alts:
                g.add((u, SKOS.altLabel, Literal(_perturb(rng, a) if noisy else a, lang="en")))
            for b in src.objects(c, SKOS.broader):
                if b in ids:
                    g.add((u, SKOS.broader, ids[b]))
        return g, ids

    g1, m1 = build("http://a.example/", False)
    g2, m2 = build("http://b.example/", True)
    truth = [(str(m1[c]), str(m2[c])) for c in m1 if c in m2]
    return g1, g2, truth


def _check(m, truth, min_f1, min_hit1):
    r = m.evaluate(truth, 0.6)
    hits = sum(m.suggestions_for(URIRef(a), 0.0, 1)["suggestions"][0]["node2"] == b for a, b in truth[:300])
    assert r["f1"] >= min_f1, r
    assert hits / 300 >= min_hit1


def test_lexical_accuracy(case):
    g1, g2, truth = case
    _check(Matcher(g1, g2, MatchConfig(method="lexical")), truth, min_f1=0.92, min_hit1=0.90)


@pytest.mark.skipif(not os.getenv("ALIGNME_BENCH_SEMANTIC"), reason="set ALIGNME_BENCH_SEMANTIC=1 (loads the model)")
def test_hybrid_accuracy(case):
    from sentence_transformers import SentenceTransformer

    g1, g2, truth = case
    model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
    _check(Matcher(g1, g2, MatchConfig(method="hybrid"), model), truth, min_f1=0.93, min_hit1=0.91)
