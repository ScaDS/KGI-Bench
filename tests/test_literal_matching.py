"""Type-stratified literal matching (issue #10).

The cases come from the Transport and MovieKG data: the same number spelled
differently, wrong numbers and years that text embeddings rank as similar,
DBpedia unit datatypes, untyped JSON values and multi-valued literals.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from kgpipe_eval.utils.alignment_utils import EntityAlignment, EntityAlignmentConfig
from rdflib import Literal, URIRef, XSD

from kgibench.metrics import triple_alignment as ta
from kgibench.metrics.literals import classify, match_literals, typed_match

LENGTH = URIRef("http://dbpedia.org/datatype/Length")
AREA = URIRef("http://dbpedia.org/datatype/Area")


def lit(text, datatype=None, lang=None):
    return Literal(text, datatype=datatype, lang=lang)


@pytest.mark.parametrize(
    "a, b, expected",
    [
        (lit("48"), lit("48.0", LENGTH), True),  # untyped JSON value against a DBpedia unit datatype
        (lit("48", XSD.integer), lit("4.8E1", XSD.double), True),  # embeddings: 0.135
        (lit("48", XSD.double), lit("84", XSD.double), False),  # embeddings: 0.715
        (lit("1995"), lit("2001", XSD.gYear), False),  # embeddings: 0.574
        (lit("1995"), lit("1995", XSD.gYear), True),
        (lit("1995-03-01", XSD.date), lit("1995", XSD.gYear), True),  # equal at the coarser precision
        (lit("1995-03-01", XSD.date), lit("1995-04", XSD.gYearMonth), False),
        (lit("2540"), lit("2540", LENGTH), True),  # a four-digit untyped value is a year or a number
        (lit("2540"), lit("2.54", XSD.double), False),  # mm vs m: no unit conversion
        (lit("346", AREA), lit("3.4285E8", XSD.double), False),
        (lit("1,234"), lit("1234", XSD.double), True),
        (lit("true", XSD.boolean), lit("1", XSD.boolean), True),
    ],
)
def test_typed_match(a, b, expected):
    assert typed_match(classify(a), classify(b)) is expected


def test_strings_and_mixed_kinds_are_left_to_the_fallback():
    assert typed_match(classify(lit("Italian", lang="en")), classify(lit("Italian"))) is None
    assert typed_match(classify(lit("48 m")), classify(lit("48", LENGTH))) is None
    assert classify(lit("48")).kind == "number"
    assert classify(lit("48"), parse_untyped=False).kind == "string"


def exact_text(a, b):
    return [[1.0 if x == y else 0.0 for y in b] for x in a]


def test_reference_duplicates_of_one_value_are_all_covered():
    ref = [lit("48", LENGTH), lit("48.0", LENGTH), lit("48.0", XSD.double)]
    pairs = match_literals([lit("48.0", XSD.double)], ref, exact_text)
    assert sorted((p.ref, p.how) for p in pairs) == [(0, "number"), (1, "duplicate"), (2, "duplicate")]


def test_multi_valued_literals_align_one_to_one():
    gen = [lit("Turkish"), lit("Turk")]
    ref = [lit("Turkish", lang="en"), lit("Turk", lang="en")]
    pairs = match_literals(gen, ref, exact_text)
    assert sorted((p.gen, p.ref) for p in pairs) == [(0, 0), (1, 1)]


def test_wrong_number_is_not_rescued_by_the_fallback():
    always_similar = lambda a, b: [[0.99 for _ in b] for _ in a]
    assert match_literals([lit("84")], [lit("48", XSD.double)], always_similar) == []


def test_fallback_none_never_matches_strings():
    assert match_literals([lit("Italy")], [lit("Italy", lang="en")], exact_text, fallback="none") == []


@pytest.fixture
def graphs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    ref = tmp_path / "ref.nt"
    ref.write_text(
        "<http://r/ship> <http://o/length> \"48\"^^<http://dbpedia.org/datatype/Length> .\n"
        "<http://r/ship> <http://o/length> \"48.0\"^^<http://www.w3.org/2001/XMLSchema#double> .\n"
        "<http://r/ship> <http://o/launch> \"1902\"^^<http://www.w3.org/2001/XMLSchema#gYear> .\n"
        "<http://r/ship> <http://o/name> \"Loth\"@en .\n"
        "<http://r/ship> <http://o/builder> <http://r/yard> .\n"
    )
    gen = tmp_path / "gen.nt"
    gen.write_text(
        "<http://g/ship> <http://o/length> \"4.8E1\"^^<http://www.w3.org/2001/XMLSchema#double> .\n"
        "<http://g/ship> <http://o/launch> \"1920\" .\n"
        "<http://g/ship> <http://o/name> \"Loth\" .\n"
        "<http://g/ship> <http://o/builder> <http://g/yard> .\n"
    )
    pairs = {"http://g/ship": "http://r/ship", "http://g/yard": "http://r/yard"}
    monkeypatch.setattr(
        ta,
        "align_entities_by_label_embedding",
        lambda tg, cfg: [EntityAlignment(source=k, target=v, score=1.0) for k, v in pairs.items()],
    )

    class Model:
        def encode(self, texts, **_):
            return np.array([[1.0, 0.0] if t == "Loth" else [0.0, 1.0] for t in texts])

    monkeypatch.setattr(ta, "get_model", lambda: Model())
    config = ta.StratifiedTripleAlignmentConfig(
        reference_kg=ref,
        entity_alignment_config=EntityAlignmentConfig(method="label_embedding", reference_kg=ref),
    )
    return ta.KgManager.load_kg(gen), config


def test_metric_counts_numbers_by_value_and_rejects_the_wrong_year(graphs):
    tg, config = graphs
    m, how = ta.eval_triple_alignment_stratified(tg, config)
    # length: 4.8E1 covers both reference spellings; name by embedding; builder by entity alignment.
    # launch: 1920 is not 1902.
    assert (m.tp, m.fp, m.fn) == (4, 1, 1)
    assert how == {"number": 1, "duplicate": 1, "embedding": 1}


def test_metric_reports_literal_alignment_counts(graphs):
    tg, config = graphs
    result = ta.StratifiedTripleAlignmentMetric().compute(tg, config)
    values = {m.name: m.value for m in result.measurements}
    assert values["precision"] == pytest.approx(0.8)
    assert values["recall"] == pytest.approx(0.8)
    assert values["literal_alignments_number"] == 1
    assert values["literal_alignments_duplicate"] == 1
