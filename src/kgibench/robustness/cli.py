"""``kgibench robustness``: audits of the evaluator itself (Vehnem/KGlab#12, REV-04)."""

from __future__ import annotations

import json
from pathlib import Path

import click

DEFAULT_THRESHOLDS = "0.80,0.85,0.90,0.95,0.97,0.99,1.0"


@click.group(name="robustness")
def robustness() -> None:
    """Check how the evaluator's alignment behaves against ground truth and across settings."""


@robustness.command(name="entity-alignment")
@click.argument("stage_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option("--bench-data", required=True, type=click.Path(exists=True, file_okay=False, path_type=Path),
              help="Movie dataset directory (holds split_<n>/).")
@click.option("--split", "split_idx", required=True, type=int, help="Reference split of this stage (stage n uses split n).")
@click.option("--thresholds", default=DEFAULT_THRESHOLDS, show_default=True, help="Comma-separated similarity thresholds.")
@click.option("--graph", default="result_eval.nt", show_default=True, help="Graph file inside STAGE_DIR.")
@click.option("-o", "--output", type=click.Path(dir_okay=False, path_type=Path), help="Write JSON here instead of stdout.")
def entity_alignment(stage_dir: Path, bench_data: Path, split_idx: int, thresholds: str, graph: str, output: Path | None) -> None:
    """Entity alignment of one stage, as the movie preset computes it, at several thresholds,
    with and without the type filter, checked against the ground truth in the IRIs."""
    import numpy as np
    from kgpipe_eval.utils.alignment_utils import (
        get_entity_uri_label_typeset_pairs,
        get_model,
        load_verified_entities,
    )
    from kgpipe_eval.utils.kg_utils import KgManager

    from kgibench.robustness.entity_alignment import Entity, NearestReference, audit, truth_scores

    verified = bench_data / f"split_{split_idx}" / "kg" / "reference" / "meta" / "verified_entities_no_seed.csv"
    seed = bench_data / "split_0" / "kg" / "seed" / "meta" / "verified_entities.csv"
    for path in (verified, seed, stage_dir / graph):
        if not path.exists():
            raise click.ClickException(f"not found: {path}")
    reference = [Entity(str(e.uri), str(e.label), frozenset([str(e.type)] if e.type else []))
                 for e in load_verified_entities(verified, delimiter="\t")]
    ignored = {str(e.uri) for e in load_verified_entities(seed, delimiter="\t")}
    tg = KgManager.load_kg(stage_dir / graph)
    generated = [Entity(str(p.uri), str(p.label), frozenset(str(t) for t in p.type_set))
                 for p in get_entity_uri_label_typeset_pairs(tg, ignored)]
    model = get_model()
    nearest = NearestReference.compute(
        generated, reference, lambda labels: model.encode(labels, convert_to_numpy=True, show_progress_bar=False)
    )
    result = {
        "stage": str(stage_dir),
        "split": split_idx,
        "generated_entities": len(generated),
        "reference_entities": len(reference),
        "similarity_quantiles": {
            str(q): round(float(v), 4) for q, v in zip((0.01, 0.05, 0.5), np.quantile(nearest.score, (0.01, 0.05, 0.5)))
        } if generated else {},
        "truth_scores": truth_scores(generated, reference),
        "rows": audit(generated, reference, nearest, [float(t) for t in thresholds.split(",")]),
    }
    text = json.dumps(result, indent=1)
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text + "\n", encoding="utf-8")
    else:
        click.echo(text)
