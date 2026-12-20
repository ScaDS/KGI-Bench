"""Audit of the label-embedding entity alignment (Vehnem/KGlab#12, REV-04).

The movie preset aligns generated entities to reference entities by the cosine similarity of
their label embeddings (nearest reference label, threshold 0.95) and keeps an alignment only if
the generated entity has a type of the reference entity. This module encodes the labels once and
then evaluates any number of thresholds, with and without the type filter:

- ``metric``: tp/fp/fn counted exactly as kgpipe_eval's ``EntityAlignmentMetric``
  (``label_embedding_and_intersecting_type`` when the type filter is on). ``tp`` counts aligned
  reference entities, ``fp`` unaligned generated entities, ``fn`` unaligned reference entities.
- ``truth``: the alignment checked against a ground truth taken from the IRIs, where the
  pipeline kept them. KGI-Bench shades every DBpedia IRI to ``<namespace>/<md5(IRI)>``, so a
  generated ``http://kg.org/rdf/<n>/resource/<md5>`` or ``http://kg.org/resource/<md5>`` is the
  reference entity ``http://kg.org/resource/<md5>``, and a ``http://dbpedia.org/resource/X`` is
  ``http://kg.org/resource/<md5(X)>``. Other IRIs (``kg.org/json/…``, ``kg.org/text/…``) have no
  ground truth and are counted as ``unknown``.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np

SEED_NS = "http://kg.org/resource/"
DBR_NS = "http://dbpedia.org/resource/"
KG_NS = "http://kg.org/"


def iri_truth(uri: str, reference_uris: set[str], seed_ns: str = SEED_NS) -> str | None:
    """Reference entity a generated IRI stands for, ``None`` if it is not in the reference,
    ``"unknown"`` if the IRI carries no identity."""
    uri = str(uri)
    if uri.startswith(DBR_NS):
        candidate = seed_ns + hashlib.md5(uri.encode()).hexdigest()
    elif uri.startswith(KG_NS) and "/resource/" in uri:
        candidate = seed_ns + uri.rsplit("/", 1)[1]
    else:
        return "unknown"
    return candidate if candidate in reference_uris else None


@dataclass(frozen=True)
class Entity:
    uri: str
    label: str
    types: frozenset[str]


@dataclass
class NearestReference:
    """For every generated entity: index of the most similar reference label and the similarity."""

    index: np.ndarray
    score: np.ndarray

    @classmethod
    def compute(cls, generated: Sequence[Entity], reference: Sequence[Entity], encode) -> "NearestReference":
        if not generated or not reference:
            return cls(np.zeros(len(generated), dtype=int), np.zeros(len(generated)))
        ref = encode([e.label for e in reference])
        gen = encode([e.label for e in generated])
        sims = gen @ ref.T
        index = sims.argmax(axis=1)
        return cls(index, sims[np.arange(len(generated)), index])


def audit(
    generated: Sequence[Entity],
    reference: Sequence[Entity],
    nearest: NearestReference,
    thresholds: Iterable[float],
    type_filters: Iterable[bool] = (True, False),
) -> list[dict]:
    """One row per (threshold, type filter): metric counts and, where known, the truth confusion."""
    reference_uris = {e.uri for e in reference}
    truth = {g.uri: iri_truth(g.uri, reference_uris) for g in generated}
    rows = []
    for type_filter in type_filters:
        for threshold in thresholds:
            aligned: dict[str, str] = {}
            for i, g in enumerate(generated):
                if nearest.score[i] < threshold - 1e-6:
                    continue
                target = reference[int(nearest.index[i])]
                if type_filter and not (target.types & g.types):
                    continue
                aligned[g.uri] = target.uri
            targets = set(aligned.values())
            tp = len(reference_uris & targets)
            fp = sum(1 for g in generated if g.uri not in aligned)
            fn = len(reference_uris - targets)
            confusion = Counter()
            for g in generated:
                t = truth[g.uri]
                a = aligned.get(g.uri)
                if t == "unknown":
                    confusion["unknown"] += 1
                elif a is None:
                    confusion["missed" if t else "correct_reject"] += 1
                elif t is None:
                    confusion["spurious"] += 1
                else:
                    confusion["correct" if a == t else "wrong_target"] += 1
            known_aligned = confusion["correct"] + confusion["wrong_target"] + confusion["spurious"]
            known_in_ref = confusion["correct"] + confusion["wrong_target"] + confusion["missed"]
            rows.append({
                "threshold": threshold,
                "type_filter": type_filter,
                "metric": {
                    "tp": tp, "fp": fp, "fn": fn,
                    "precision": tp / (tp + fp) if tp + fp else 0.0,
                    "recall": tp / (tp + fn) if tp + fn else 0.0,
                },
                "truth": {
                    **{k: confusion[k] for k in ("correct", "wrong_target", "missed", "spurious", "correct_reject", "unknown")},
                    "alignment_precision": confusion["correct"] / known_aligned if known_aligned else None,
                    "alignment_recall": confusion["correct"] / known_in_ref if known_in_ref else None,
                },
            })
    return rows


def truth_scores(generated: Sequence[Entity], reference: Sequence[Entity]) -> dict | None:
    """Entity scores with the IRI ground truth as the alignment (no labels, no types).

    ``None`` if no generated entity has a known truth. Only meaningful when nearly all are known.
    """
    reference_uris = {e.uri for e in reference}
    truth = {g.uri: iri_truth(g.uri, reference_uris) for g in generated}
    known = [u for u, t in truth.items() if t != "unknown"]
    if not known:
        return None
    targets = {truth[u] for u in known if truth[u]}
    tp = len(targets)
    fp = sum(1 for u in known if truth[u] is None)
    duplicates = sum(1 for u in known if truth[u]) - tp
    fn = len(reference_uris - targets)
    return {
        "known_share": len(known) / len(generated),
        "tp": tp, "fp": fp, "fn": fn, "duplicates": duplicates,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
    }
