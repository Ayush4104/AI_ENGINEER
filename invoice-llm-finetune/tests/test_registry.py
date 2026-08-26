import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from registry import ModelRegistry  # noqa: E402


def test_register_and_latest(tmp_path):
    reg_path = tmp_path / "runs.json"
    reg = ModelRegistry(str(reg_path))

    reg.register_run("run-1", "outputs/run-1/adapter", "outputs/run-1/config_used.yaml", {"eval_loss": 1.2})
    reg.register_run("run-2", "outputs/run-2/adapter", "outputs/run-2/config_used.yaml", {"eval_loss": 0.9})

    latest = reg.latest()
    assert latest["run_id"] == "run-2"


def test_best_min_mode(tmp_path):
    reg_path = tmp_path / "runs.json"
    reg = ModelRegistry(str(reg_path))

    reg.register_run("run-1", "adapter-1", "cfg-1", {"eval_loss": 1.2})
    reg.register_run("run-2", "adapter-2", "cfg-2", {"eval_loss": 0.9})
    reg.register_run("run-3", "adapter-3", "cfg-3", {"eval_loss": 1.5})

    best = reg.best(metric="eval_loss", mode="min")
    assert best["run_id"] == "run-2"


def test_empty_registry_returns_none(tmp_path):
    reg_path = tmp_path / "runs.json"
    reg = ModelRegistry(str(reg_path))

    assert reg.latest() is None
    assert reg.best() is None


def test_list_runs_returns_all(tmp_path):
    reg_path = tmp_path / "runs.json"
    reg = ModelRegistry(str(reg_path))

    reg.register_run("run-1", "adapter-1", "cfg-1", {"eval_loss": 1.2})
    reg.register_run("run-2", "adapter-2", "cfg-2", {"eval_loss": 0.9})

    runs = reg.list_runs()
    assert len(runs) == 2
    assert {r["run_id"] for r in runs} == {"run-1", "run-2"}
