"""Regression tests for ``kgibench evaluate --benchmark movie`` result writing (issue #4).

Dataset loading, KG loading and metric execution are stubbed: these tests cover
where results are written, not metric values.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from click.testing import CliRunner

from kgibench.cli import main as cli_main


@pytest.fixture
def pipeline_output(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    out = tmp_path / "rdf_base"
    for i in (1, 2):
        (out / f"stage_{i}").mkdir(parents=True)
        (out / f"stage_{i}" / "result.nt").write_text("")
    bench = tmp_path / "film_100"
    bench.mkdir()

    monkeypatch.setattr(cli_main, "load_dataset", lambda path: SimpleNamespace(ontology=path / "ontology.ttl"))
    monkeypatch.setattr(cli_main, "_movie_confs", lambda dataset, i: {})
    monkeypatch.setattr(cli_main.KgManager, "load_kg", staticmethod(lambda path: path))
    monkeypatch.setattr(cli_main.KgpipeEvaluator, "run", lambda self, tg, metrics, confs: [])
    monkeypatch.setattr(cli_main, "_results_to_jsonable", lambda results: [{"metric": "stub"}])
    return out


def _invoke(*args: str):
    return CliRunner().invoke(cli_main.cli, ["evaluate", *args], catch_exceptions=False)


def test_movie_preset_writes_eval_results_into_each_stage(pipeline_output: Path):
    bench = pipeline_output.parent / "film_100"
    result = _invoke(str(pipeline_output), "--benchmark", "movie", "--bench-data", str(bench))
    assert result.exit_code == 0, result.output
    for i in (1, 2):
        written = pipeline_output / f"stage_{i}" / "eval_results.json"
        assert json.loads(written.read_text()) == [{"metric": "stub"}]


def test_movie_preset_output_option_writes_single_stage(pipeline_output: Path, tmp_path: Path):
    bench = pipeline_output.parent / "film_100"
    target = tmp_path / "out" / "stage_2.json"
    result = _invoke(
        str(pipeline_output), "--benchmark", "movie", "--bench-data", str(bench),
        "--stage", "2", "--output", str(target),
    )
    assert result.exit_code == 0, result.output
    assert json.loads(target.read_text()) == [{"metric": "stub"}]
    assert not (pipeline_output / "stage_2" / "eval_results.json").exists()


def test_movie_preset_output_option_rejects_several_stages(pipeline_output: Path, tmp_path: Path):
    bench = pipeline_output.parent / "film_100"
    result = _invoke(
        str(pipeline_output), "--benchmark", "movie", "--bench-data", str(bench),
        "--output", str(tmp_path / "all.json"),
    )
    assert result.exit_code != 0
    assert "single stage" in result.output
    assert not (tmp_path / "all.json").exists()


def test_movie_preset_runs_consistency_metrics_by_default():
    names = [type(m).__name__ for m in cli_main._movie_metrics("embedding")]
    assert names[:4] == ["CountMetric", "EntityAlignmentMetric", "DuplicateMetric", "TripleAlignmentMetric"]
    assert set(names[4:]) == {m.__name__ for m in cli_main.CONSISTENCY_METRICS}
    assert [type(m).__name__ for m in cli_main._movie_metrics("embedding", consistency=False)] == names[:4]


def test_movie_preset_consistency_needs_an_ontology(pipeline_output: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(cli_main, "load_dataset", lambda path: SimpleNamespace(ontology=None))
    bench = pipeline_output.parent / "film_100"
    result = CliRunner().invoke(cli_main.cli, ["evaluate", str(pipeline_output), "--benchmark", "movie",
                                               "--bench-data", str(bench)])
    assert result.exit_code != 0
    assert "--no-consistency" in result.output
    ok = _invoke(str(pipeline_output), "--benchmark", "movie", "--bench-data", str(bench), "--no-consistency")
    assert ok.exit_code == 0, ok.output
