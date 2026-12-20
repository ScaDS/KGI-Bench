"""The movie preset on a tiny incremental bundle, with the real metrics (Vehnem/kglab Transport task).

The bundle has the layout ODIBEL's kgi_incremental.py writes for a non-movie domain: kg.org
namespace, a split-0 seed, a seed-free cumulative reference and four-column entity gold.
Expected counts are worked out by hand in the comments. Needs the sentence-transformers model
of the preset in the local Hugging Face cache; skipped otherwise.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from click.testing import CliRunner

os.environ.setdefault("HF_HUB_OFFLINE", "1")  # before sentence_transformers / huggingface_hub load
pytest.importorskip("sentence_transformers")

from kgibench.cli import main as cli_main  # noqa: E402

R, O = "http://kg.org/resource/", "http://kg.org/ontology/"
S = "http://kg.org/rdf/1/resource/"
TYPE = "<http://www.w3.org/1999/02/22-rdf-syntax-ns#type>"
LABEL = "<http://www.w3.org/2000/01/rdf-schema#label>"
DOUBLE = "<http://www.w3.org/2001/XMLSchema#double>"

SEED = [
    f'<{R}ford> {TYPE} <{O}Organisation> .', f'<{R}ford> {LABEL} "Ford Motor Company"@en .',
    f'<{R}ford> <{O}country> <{R}usa> .', f'<{R}usa> {TYPE} <{O}Country> .', f'<{R}usa> {LABEL} "United States"@en .',
]
# Seed-free reference of stage 1: two new vehicles; ford keeps label and type because a new fact points to it.
GOLD = [
    f'<{R}modelt> {TYPE} <{O}MeanOfTransportation> .', f'<{R}modelt> {LABEL} "Ford Model T"@en .',
    f'<{R}modelt> <{O}manufacturer> <{R}ford> .', f'<{R}modelt> <{O}length> "4.2"^^{DOUBLE} .',
    f'<{R}b747> {TYPE} <{O}MeanOfTransportation> .', f'<{R}b747> {LABEL} "Boeing 747"@en .',
    f'<{R}ford> {TYPE} <{O}Organisation> .', f'<{R}ford> {LABEL} "Ford Motor Company"@en .',
]
# Integration result after seed removal: the Model T matches; it also gets a fact with a wrong
# predicate (builder); the 747 lost its type.
RESULT = [
    f'<{S}m> {TYPE} <{O}MeanOfTransportation> .', f'<{S}m> {LABEL} "Ford Model T"@en .',
    f'<{S}m> <{O}manufacturer> <{R}ford> .', f'<{S}m> <{O}length> "4.2"^^{DOUBLE} .',
    f'<{S}m> <{O}builder> <{R}ford> .',
    f'<{S}b> {LABEL} "Boeing 747"@en .',
    f'<{R}ford> {TYPE} <{O}Organisation> .', f'<{R}ford> {LABEL} "Ford Motor Company"@en .',
]
HEADER = "dataset\tentity_id\tentity_label\tentity_type\n"


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


@pytest.fixture
def bench(tmp_path: Path) -> Path:
    root = tmp_path / "bundle"
    _write(root / "ontology.ttl", "")
    _write(root / "split_0/kg/seed/data.nt", "\n".join(SEED) + "\n")
    seed_rows = f"dataset\t{R}ford\tFord Motor Company\t{O}Organisation\ndataset\t{R}usa\tUnited States\t{O}Country\n"
    _write(root / "split_0/kg/seed/meta/verified_entities.csv", HEADER + seed_rows)
    _write(root / "split_0/kg/reference/meta/verified_entities.csv", HEADER + seed_rows)
    ref = root / "split_1/kg/reference"
    _write(ref / "data_agg_eval_noo.nt", "\n".join(GOLD) + "\n")
    new_rows = f"dataset\t{R}b747\tBoeing 747\t{O}MeanOfTransportation\ndataset\t{R}modelt\tFord Model T\t{O}MeanOfTransportation\n"
    _write(ref / "meta/verified_entities.csv", HEADER + seed_rows + new_rows)
    _write(ref / "meta/verified_entities_no_seed.csv", HEADER + new_rows)
    _write(root / "split_1/sources/rdf/data.nt", "")
    for rel in ("split_0/kg/seed/data", "split_0/kg/reference/data", "split_1/kg/reference/data", "split_1/sources/rdf/data"):
        (root / rel).mkdir(parents=True, exist_ok=True)
    return root


def _evaluate(bench: Path, stage_dir: Path, *options: str) -> dict[str, dict[str, float]]:
    result = CliRunner().invoke(cli_main.cli, ["evaluate", str(stage_dir), "--benchmark", "movie", "--bench-data", str(bench),
                                               *options], catch_exceptions=False)
    assert result.exit_code == 0, result.output
    data = json.loads((stage_dir / "eval_results.json").read_text())
    return {m["metric"]: {x["name"]: x["value"] for x in m["measurements"]} for m in data}


@pytest.mark.parametrize("cache", ["--embedding-cache", "--no-embedding-cache"])
def test_counts_on_a_known_result(bench: Path, tmp_path: Path, cache: str):
    stage = tmp_path / "run" / "stage_1"
    _write(stage / "result_eval.nt", "\n".join(RESULT) + "\n")
    scores = _evaluate(bench, stage, cache)

    # Entities: the seed entity ford is ignored on the prediction side. Model T matches by label and
    # type. The 747 has no type, so the type filter rejects it: one false positive, one false negative.
    ent = scores["EntityAlignmentMetric"]
    assert (ent["tp"], ent["fp"], ent["fn"]) == (1, 1, 1)

    # Triples: Model T type, label, manufacturer (object is the seed entity), length; 747 label;
    # ford label and type -> 7 aligned. builder has no reference triple -> 1 false positive.
    # The 747's type is missing -> 1 false negative.
    tri = scores["TripleAlignmentMetric"]
    assert (tri["tp"], tri["fp"], tri["fn"]) == (7, 1, 1)


def test_seed_only_result_gets_no_credit_for_new_content(bench: Path, tmp_path: Path):
    # A pipeline that integrates nothing returns the seed. Scored without seed removal (the
    # fallback this preset must not use), it still earns no content fact: the reference holds
    # only new facts plus the labels and types of the seed entities they point to.
    from kgpipe.datasets.multipart_multisource import load_dataset
    from kgpipe_eval.metrics.triple_alignment import TripleAlignmentMetric
    from kgpipe_eval.utils.kg_utils import KgManager

    path = tmp_path / "seed_only.nt"
    _write(path, "\n".join(SEED) + "\n")
    confs = cli_main._movie_confs(load_dataset(bench), 1)
    result = TripleAlignmentMetric().compute(KgManager.load_kg(path), confs["TripleAlignmentMetric"])
    tri = {m.name: m.value for m in result.measurements}
    assert tri["tp"] == 2  # ford label and type only
    assert tri["fn"] == len(GOLD) - 2
    assert tri["fp"] == len(SEED) - 2


@pytest.mark.xfail(strict=True, raises=RuntimeError,
                   reason="kgpipe_eval EntityAlignment fails on an empty prediction (all entities ignored as seed)")
def test_entity_alignment_when_every_predicted_entity_is_a_seed_entity(bench: Path, tmp_path: Path):
    stage = tmp_path / "run" / "stage_1"
    _write(stage / "result_eval.nt", "\n".join(SEED) + "\n")
    assert _evaluate(bench, stage)["EntityAlignmentMetric"]["tp"] == 0


def test_each_graph_is_parsed_once_per_stage(bench: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """kgpipe_eval re-parses a KG given as a path on every access; the preset passes parsed graphs (#12)."""
    stage = tmp_path / "run" / "stage_1"
    _write(stage / "result_eval.nt", "\n".join(RESULT) + "\n")
    parsed: list[str] = []
    original = cli_main.Graph.parse

    def counting_parse(self, source=None, *args, **kwargs):
        parsed.append(Path(str(source)).name)
        return original(self, source, *args, **kwargs)

    monkeypatch.setattr(cli_main.Graph, "parse", counting_parse)
    _evaluate(bench, stage)
    assert parsed.count("result_eval.nt") == 1
    assert parsed.count("data_agg_eval_noo.nt") == 1


def test_device_cpu_gives_the_known_counts(bench: Path, tmp_path: Path):
    stage = tmp_path / "run" / "stage_1"
    _write(stage / "result_eval.nt", "\n".join(RESULT) + "\n")
    scores = _evaluate(bench, stage, "--device", "cpu")
    assert (scores["EntityAlignmentMetric"]["tp"], scores["TripleAlignmentMetric"]["tp"]) == (1, 7)


def test_device_cuda_without_a_gpu_fails_clearly(bench: Path, tmp_path: Path):
    torch = pytest.importorskip("torch")
    if torch.cuda.is_available():
        pytest.skip("a CUDA device is present")
    stage = tmp_path / "run" / "stage_1"
    _write(stage / "result_eval.nt", "\n".join(RESULT) + "\n")
    result = CliRunner().invoke(cli_main.cli, ["evaluate", str(stage), "--benchmark", "movie", "--bench-data", str(bench),
                                               "--device", "cuda"])
    assert result.exit_code != 0
    assert "torch sees no CUDA device" in str(result.exception)
