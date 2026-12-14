"""Unit tests of the matching algorithm (lexical only, no language model needed)."""
import numpy as np
import pytest
from rdflib import Graph, URIRef

from app.matcher import MatchConfig, Matcher, readable_local_name
from tests.conftest import FILE_A, FILE_B

A = "http://a.example/"
B = "http://b.example/"


def graph(ttl: str) -> Graph:
    return Graph().parse(data=ttl, format="turtle")


@pytest.fixture(scope="module")
def m():
    return Matcher(graph(FILE_A), graph(FILE_B), MatchConfig(method="lexical"))


def best(m, uri):
    return m.suggestions_for(URIRef(uri), 0.0, 1)["suggestions"][0]


def test_concept_scheme_is_not_a_concept(m):
    assert URIRef(A + "scheme") not in m.idx1.pos
    assert URIRef(B + "scheme") not in m.idx2.pos


def test_identical_labels_are_exact_matches(m):
    s = best(m, A + "cat")
    assert s["node2"] == B + "cat"
    assert s["is_exact_match"] and s["suggested_relation"] == "exactMatch"
    assert s["similarity"] >= 0.9


def test_alt_label_and_typo_and_plural_are_found(m):
    assert best(m, A + "dog")["node2"] == B + "dog"          # A's altLabel == B's prefLabel
    assert best(m, A + "dog")["shares_label"]
    assert best(m, A + "eagle")["node2"] == B + "eagle"      # "Eagle" / "Eagel"
    assert best(m, A + "mammal")["node2"] == B + "mammals"   # singular / plural
    assert best(m, A + "bird")["node2"] == B + "birds"


def test_global_alignment_is_one_to_one_and_correct(m):
    pairs = {(p["node1"], p["node2"]) for p in m.global_alignment(0.5)}
    expected = {(A + x, B + y) for x, y in [("animal", "animals"), ("mammal", "mammals"), ("dog", "dog"),
                                           ("cat", "cat"), ("bird", "birds"), ("eagle", "eagle")]}
    assert pairs == expected
    targets = [b for _, b in pairs]
    assert len(targets) == len(set(targets))


def test_evaluate_accepts_both_orientations(m):
    ref = [(A + "cat", B + "cat"), (B + "dog", A + "dog")]
    r = m.evaluate(ref, 0.5)
    assert r["reference_pairs"] == 2 and r["true_positives"] == 2 and r["recall"] == 1.0
    assert m.evaluate([("http://x/1", "http://y/2")], 0.5)["unknown_reference_pairs"]


def test_transposed_is_consistent(m):
    t = m.transposed()
    assert t.transposed() is m
    s = t.suggestions_for(URIRef(B + "cat"), 0.0, 1)["suggestions"][0]
    assert s["node2"] == A + "cat"
    i, j = m.idx1.pos[URIRef(A + "cat")], m.idx2.pos[URIRef(B + "cat")]
    assert t.score[j, i] == m.score[i, j]


def test_compare_reports_rank(m):
    r = m.compare(URIRef(A + "cat"), URIRef(B + "dog"))
    assert r["rank"] > 1 and r["best_for_source"]["node2"] == B + "cat"
    assert m.compare(URIRef(A + "cat"), URIRef(B + "cat"))["rank"] == 1


def test_structure_breaks_ties_between_identical_labels():
    # two "Other" concepts in each file; only the hierarchy tells them apart
    g1 = graph("""@prefix skos: <http://www.w3.org/2004/02/skos/core#> . @prefix a: <http://a.example/> .
        a:tools skos:prefLabel "Tools"@en . a:food skos:prefLabel "Food"@en .
        a:o1 skos:prefLabel "Other"@en ; skos:broader a:tools .
        a:o2 skos:prefLabel "Other"@en ; skos:broader a:food .""")
    g2 = graph("""@prefix skos: <http://www.w3.org/2004/02/skos/core#> . @prefix b: <http://b.example/> .
        b:food skos:prefLabel "Food"@en . b:tools skos:prefLabel "Tools"@en .
        b:x skos:prefLabel "Other"@en ; skos:broader b:food .
        b:y skos:prefLabel "Other"@en ; skos:broader b:tools .""")
    m = Matcher(g1, g2, MatchConfig(method="lexical"))
    pairs = {(p["node1"], p["node2"]) for p in m.global_alignment(0.5)}
    assert (A + "o1", B + "y") in pairs and (A + "o2", B + "x") in pairs


def test_narrower_relation_is_predicted():
    g1 = graph("""@prefix skos: <http://www.w3.org/2004/02/skos/core#> .
        <http://a.example/water> skos:prefLabel "Water"@en .""")
    g2 = graph("""@prefix skos: <http://www.w3.org/2004/02/skos/core#> .
        <http://b.example/wp> skos:prefLabel "Water pollution"@en .""")
    m = Matcher(g1, g2, MatchConfig(method="lexical"))
    assert m.compare(URIRef(A + "water"), URIRef(B + "wp"))["suggested_relation"] == "narrowMatch"
    assert m.transposed().compare(URIRef(B + "wp"), URIRef(A + "water"))["suggested_relation"] == "broadMatch"


def test_mapping_declared_in_second_file_is_inverted():
    g1 = graph("""@prefix skos: <http://www.w3.org/2004/02/skos/core#> .
        <http://a.example/fruit> skos:prefLabel "Fruit"@en .""")
    g2 = graph("""@prefix skos: <http://www.w3.org/2004/02/skos/core#> .
        <http://b.example/apple> skos:prefLabel "Apple"@en ; skos:broadMatch <http://a.example/fruit> .""")
    m = Matcher(g1, g2, MatchConfig(method="lexical"))
    # "apple broadMatch fruit" (file 2) means "fruit narrowMatch apple" read from file 1
    r = m.compare(URIRef(A + "fruit"), URIRef(B + "apple"))
    assert r["suggested_relation"] == "narrowMatch" and r["similarity"] >= 0.9


def test_greek_accents_and_final_sigma_are_normalised():
    g1 = graph('<http://a.example/1> <http://www.w3.org/2004/02/skos/core#prefLabel> "Δήμος Αθηναίων"@el .', )
    g2 = graph('<http://b.example/1> <http://www.w3.org/2004/02/skos/core#prefLabel> "ΔΗΜΟΣ ΑΘΗΝΑΙΩΝ"@el .')
    m = Matcher(g1, g2, MatchConfig(method="lexical"))
    assert m.exact[0, 0]


def test_blockwise_computation_equals_single_block():
    g1, g2 = graph(FILE_A), graph(FILE_B)
    small = Matcher(g1, g2, MatchConfig(method="lexical", block_cells=3))
    big = Matcher(g1, g2, MatchConfig(method="lexical"))
    for k in ("jaro_winkler", "token_set", "dice"):
        np.testing.assert_allclose(small.signals[k], big.signals[k], rtol=1e-6)
    np.testing.assert_allclose(small.score, big.score, rtol=1e-6)


def test_too_large_is_refused():
    from app.matcher import MatchTooLarge
    with pytest.raises(MatchTooLarge):
        Matcher(graph(FILE_A), graph(FILE_B), MatchConfig(max_cells=4))


def test_empty_graph_does_not_crash():
    m = Matcher(Graph(), graph(FILE_B), MatchConfig(method="lexical"))
    assert m.global_alignment(0.0) == []


@pytest.mark.parametrize("uri,expected", [
    ("http://x.org/MaterialsHandling", "Materials Handling"),
    ("http://x.org/water_pollution", "water pollution"),
    ("http://x.org/c_1234", None),
    ("http://x.org/007d7f83-3e2e-4aca-8f6f-5ec9ce5c8fb8", None),
])
def test_readable_local_name(uri, expected):
    assert readable_local_name(uri) == expected
