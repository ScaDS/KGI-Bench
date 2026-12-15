"""Entity alignment audit (Vehnem/KGlab#12, REV-04): counting, type filter, IRI ground truth."""

from __future__ import annotations

import hashlib

import numpy as np

from kgibench.robustness.entity_alignment import Entity, NearestReference, audit, iri_truth, truth_scores

PERSON = frozenset({"http://kg.org/ontology/Person"})
FILM = frozenset({"http://kg.org/ontology/Film"})


def md5(text: str) -> str:
    return hashlib.md5(text.encode()).hexdigest()


def ref(name: str, types=PERSON) -> Entity:
    return Entity(f"http://kg.org/resource/{md5(name)}", name, types)


def test_iri_truth_reads_shaded_and_dbpedia_iris():
    refs = {f"http://kg.org/resource/{md5('http://dbpedia.org/resource/Ada')}"}
    ada = md5("http://dbpedia.org/resource/Ada")
    assert iri_truth(f"http://kg.org/rdf/1/resource/{ada}", refs) == f"http://kg.org/resource/{ada}"
    assert iri_truth("http://dbpedia.org/resource/Ada", refs) == f"http://kg.org/resource/{ada}"
    assert iri_truth(f"http://kg.org/rdf/1/resource/{md5('other')}", refs) is None
    assert iri_truth("http://kg.org/json/abc", refs) == "unknown"


def one_hot_encoder(vocabulary):
    index = {label.lower(): i for i, label in enumerate(vocabulary)}

    def encode(labels):
        out = np.zeros((len(labels), len(index)))
        for row, label in enumerate(labels):
            out[row, index[label.lower()]] = 1.0
        return out

    return encode


def test_type_filter_counts_untyped_but_correct_entities_as_errors():
    reference = [ref("Ada"), ref("Bob")]
    generated = [
        Entity(reference[0].uri.replace("kg.org/resource", "kg.org/rdf/1/resource"), "Ada", PERSON),
        Entity(reference[1].uri.replace("kg.org/resource", "kg.org/rdf/1/resource"), "Bob", frozenset()),
    ]
    nearest = NearestReference.compute(generated, reference, one_hot_encoder(["Ada", "Bob"]))
    rows = {(r["threshold"], r["type_filter"]): r for r in audit(generated, reference, nearest, [0.95])}
    with_types, without = rows[(0.95, True)], rows[(0.95, False)]
    assert (with_types["metric"]["tp"], with_types["metric"]["fp"], with_types["metric"]["fn"]) == (1, 1, 1)
    assert with_types["truth"]["missed"] == 1 and with_types["truth"]["correct"] == 1
    assert (without["metric"]["tp"], without["metric"]["fp"], without["metric"]["fn"]) == (2, 0, 0)
    assert without["truth"]["alignment_precision"] == 1.0


def test_same_label_aligns_to_the_wrong_entity_and_truth_sees_it():
    reference = [ref("Ada"), ref("ada")]  # two reference entities whose labels embed identically here
    generated = [Entity(reference[1].uri.replace("kg.org/resource", "kg.org/rdf/1/resource"), "ada", PERSON)]
    nearest = NearestReference.compute(generated, reference, one_hot_encoder(["Ada"]))
    row = audit(generated, reference, nearest, [0.95], type_filters=(False,))[0]
    assert row["truth"]["wrong_target"] == 1 and row["metric"]["tp"] == 1


def test_threshold_drops_weak_alignments_and_unknown_iris_are_counted():
    reference = [ref("Ada")]
    generated = [Entity("http://kg.org/json/1", "Ada", PERSON)]
    nearest = NearestReference(np.array([0]), np.array([0.9]))
    rows = audit(generated, reference, nearest, [0.85, 0.95], type_filters=(True,))
    assert [r["metric"]["tp"] for r in rows] == [1, 0]
    assert all(r["truth"]["unknown"] == 1 for r in rows)


def test_truth_scores_count_duplicates_separately():
    reference = [ref("Ada"), ref("Bob")]
    ada = reference[0].uri
    generated = [
        Entity(ada.replace("kg.org/resource", "kg.org/rdf/1/resource"), "Ada", PERSON),
        Entity(ada.replace("kg.org/resource", "kg.org/rdf/2/resource"), "Ada", PERSON),
        Entity(f"http://kg.org/rdf/1/resource/{md5('nobody')}", "Nobody", PERSON),
    ]
    scores = truth_scores(generated, reference)
    assert (scores["tp"], scores["fp"], scores["fn"], scores["duplicates"]) == (1, 1, 1, 1)
    assert truth_scores([Entity("http://kg.org/json/1", "Ada", PERSON)], reference) is None
