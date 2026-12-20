"""Triple alignment with type-stratified literal matching (ScaDS/KGI-Bench#10).

Same procedure as ``kgpipe_eval.metrics.TripleAlignmentMetric`` except for literal objects:

- ``kgpipe_eval`` aligns, per subject and predicate, only the single most similar
  pair of literal texts (MiniLM embeddings, threshold 0.5, datatype ignored).
  Numbers are judged by their spelling ("48" vs "84" aligns, "48" vs "4.8E1" does
  not), and multi-valued literals lose all but one value.
- Here numbers, dates and booleans are compared by value
  (:mod:`kgibench.metrics.literals`), strings and mixed kinds fall back to the same
  embedding similarity, and the alignment is one-to-one over all literal values.

Entity alignment, blank-node mapping and the counting of tp/fp/fn are those of
``kgpipe_eval`` (the blank-node signature code is ported because it is local to
that function there). Evaluation moves from KGpipe to KGI-Bench (ScaDS/KGpipe#42).
"""

from __future__ import annotations

from collections import Counter
from typing import Literal as TypingLiteral

import numpy as np
from rdflib import BNode, URIRef
from rdflib.term import Literal as RdLiteral

from kgpipe_eval.api import Measurement, Metric, MetricResult
from kgpipe_eval.metrics.triple_alignment import TripleAlignmentConfig
from kgpipe_eval.utils.alignment_utils import TripleAlignment, align_entities_by_label_embedding, get_model
from kgpipe_eval.utils.kg_utils import KgManager, TripleGraph
from kgpipe_eval.utils.measurement_utils import BCMeasurement

from kgibench.metrics.literals import match_literals


class StratifiedTripleAlignmentConfig(TripleAlignmentConfig):
    """``TripleAlignmentConfig`` plus the literal-matching settings."""

    numeric_rel_tol: float = 1e-9
    parse_untyped_literals: bool = True
    literal_fallback: TypingLiteral["embedding", "none"] = "embedding"


def _bnode_map(gen, ref) -> dict[str, object]:
    def signature(g, b):
        return tuple(sorted((str(p), str(o)) for _, p, o in g.triples((b, None, None))))

    def by_signature(g):
        out: dict[tuple, list] = {}
        for s in {s for s, _, _ in g.triples((None, None, None)) if isinstance(s, BNode)}:
            out.setdefault(signature(g, s), []).append(s)
        return out

    ref_sig, gen_sig = by_signature(ref), by_signature(gen)
    mapping: dict[str, object] = {}
    for sig, gen_nodes in gen_sig.items():
        ref_nodes = ref_sig.get(sig, [])
        if ref_nodes and len(ref_nodes) == len(gen_nodes):
            for g, r in zip(sorted(gen_nodes, key=str), sorted(ref_nodes, key=str)):
                mapping[str(g)] = r
    return mapping


def align_triples_stratified(tg: TripleGraph, config: StratifiedTripleAlignmentConfig) -> tuple[list[TripleAlignment], Counter]:
    """Return the triple alignments and a count of literal alignments by how they matched."""
    ref_tg = KgManager.load_kg(config.reference_kg)
    gen_graph = tg._graph()
    ref_graph = ref_tg._graph()
    bnodes = _bnode_map(gen_graph, ref_graph)

    ent_cfg = config.entity_alignment_config
    if getattr(ent_cfg, "reference_kg", None) is None and getattr(ent_cfg, "verified_entities_path", None) is None:
        ent_cfg = ent_cfg.model_copy(update={"reference_kg": config.reference_kg})
    best: dict[str, tuple[float, object]] = {}
    for a in align_entities_by_label_embedding(tg, ent_cfg):
        key = str(a.source)
        if key not in best or a.score > best[key][0]:
            target = URIRef(a.target) if isinstance(a.target, str) else a.target
            best[key] = (float(a.score), target)
    to_ref = {k: v for k, (_, v) in best.items()}

    def mapped(term):
        return to_ref.get(str(term), bnodes.get(str(term), term))

    model = get_model() if config.literal_fallback == "embedding" else None
    cache: dict[str, np.ndarray] = {}

    def embed(texts: list[str]) -> np.ndarray:
        missing = [t for t in dict.fromkeys(texts) if t not in cache]
        if missing:
            vectors = model.encode(missing, convert_to_numpy=True, show_progress_bar=False)
            cache.update({t: vectors[k] for k, t in enumerate(missing)})
        return np.stack([cache[t] for t in texts])

    def similarity(a: list[str], b: list[str]):
        return np.dot(embed(a), embed(b).T)

    alignments: list[TripleAlignment] = []
    how = Counter()
    for gs, gp in gen_graph.subject_predicates(unique=True):
        ref_s = mapped(gs)
        gen_objects = list(gen_graph.objects(gs, gp))
        ref_objects = list(ref_graph.objects(ref_s, gp))
        if not ref_objects:
            continue
        gen_lits = [o for o in gen_objects if isinstance(o, RdLiteral)]
        ref_lits = [o for o in ref_objects if isinstance(o, RdLiteral)]
        if gen_lits and ref_lits:
            for pair in match_literals(
                gen_lits,
                ref_lits,
                similarity if model is not None else None,
                threshold=config.value_sim_threshold,
                rel_tol=config.numeric_rel_tol,
                parse_untyped=config.parse_untyped_literals,
                fallback=config.literal_fallback,
            ):
                how[pair.how] += 1
                alignments.append(TripleAlignment(source=(gs, gp, gen_lits[pair.gen]), target=(ref_s, gp, ref_lits[pair.ref])))
        ref_entities = {o for o in ref_objects if not isinstance(o, RdLiteral)}
        for o in gen_objects:
            if isinstance(o, RdLiteral):
                continue
            ref_o = mapped(o)
            if ref_o in ref_entities:
                alignments.append(TripleAlignment(source=(gs, gp, o), target=(ref_s, gp, ref_o)))
    return alignments, how


def eval_triple_alignment_stratified(tg: TripleGraph, config: StratifiedTripleAlignmentConfig) -> tuple[BCMeasurement, Counter]:
    alignments, how = align_triples_stratified(tg, config)
    ref_triples = set(KgManager.load_kg(config.reference_kg).triples((None, None, None)))
    gen_triples = set(tg.triples((None, None, None)))
    aligned_ref = {a.target for a in alignments}
    aligned_gen = {a.source for a in alignments}
    return BCMeasurement(tp=len(aligned_ref), fp=len(gen_triples - aligned_gen), tn=0, fn=len(ref_triples - aligned_ref)), how


class StratifiedTripleAlignmentMetric(Metric):
    """Triple precision/recall with literals compared by type (numbers and dates by value)."""

    key = "StratifiedTripleAlignmentMetric"
    description = "Triple alignment; numbers, dates and booleans compared by value, strings by embedding"

    def compute(self, kg, config: StratifiedTripleAlignmentConfig):
        m, how = eval_triple_alignment_stratified(kg, config)
        measurements = [
            Measurement(name="tp", value=m.tp, unit="number"),
            Measurement(name="fp", value=m.fp, unit="number"),
            Measurement(name="tn", value=m.tn, unit="number"),
            Measurement(name="fn", value=m.fn, unit="number"),
            Measurement(name="precision", value=m.precision(), unit="percentage"),
            Measurement(name="recall", value=m.recall(), unit="percentage"),
            Measurement(name="f1_score", value=m.f1_score(), unit="percentage"),
        ]
        for kind in ("number", "temporal", "boolean", "embedding", "duplicate"):
            measurements.append(Measurement(name=f"literal_alignments_{kind}", value=how.get(kind, 0), unit="number"))
        return MetricResult(
            metric=self,
            measurements=measurements,
            summary=f"Triple alignment, literals by type (fallback {config.literal_fallback})",
        )
