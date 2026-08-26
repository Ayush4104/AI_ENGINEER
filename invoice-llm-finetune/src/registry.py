"""
A minimal local "model registry": every training run is appended as a
record (with its adapter path, config, metrics, and timestamp) to a JSON
file. This stands in for a real registry (MLflow, W&B, SageMaker, etc.)
so the pipeline has a clear, inspectable place where "the best model" is
promoted from.

CLI usage:
    python src/registry.py latest             # print path of most recent run's adapter
    python src/registry.py best --metric eval_loss --mode min
    python src/registry.py list
"""
import argparse
import json
import time
from pathlib import Path
from typing import Optional


class ModelRegistry:
    def __init__(self, path: str = "registry/runs.json"):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            self._write([])

    def _read(self):
        with self.path.open() as f:
            return json.load(f)

    def _write(self, runs):
        with self.path.open("w") as f:
            json.dump(runs, f, indent=2)

    def register_run(self, run_id: str, adapter_path: str, config_path: str, metrics: dict):
        runs = self._read()
        runs.append({
            "run_id": run_id,
            "adapter_path": adapter_path,
            "config_path": config_path,
            "metrics": metrics,
            "registered_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        })
        self._write(runs)
        return runs[-1]

    def list_runs(self):
        return self._read()

    def latest(self) -> Optional[dict]:
        runs = self._read()
        return runs[-1] if runs else None

    def best(self, metric: str = "eval_loss", mode: str = "min") -> Optional[dict]:
        runs = [r for r in self._read() if r["metrics"].get(metric) is not None]
        if not runs:
            return None
        reverse = mode == "max"
        runs.sort(key=lambda r: r["metrics"][metric], reverse=reverse)
        return runs[0]


def main():
    parser = argparse.ArgumentParser(description="Query the local model registry")
    parser.add_argument("command", choices=["latest", "best", "list"])
    parser.add_argument("--metric", type=str, default="eval_loss")
    parser.add_argument("--mode", type=str, default="min", choices=["min", "max"])
    parser.add_argument("--path", type=str, default="registry/runs.json")
    args = parser.parse_args()

    reg = ModelRegistry(args.path)

    if args.command == "latest":
        run = reg.latest()
        print(run["adapter_path"] if run else "")
    elif args.command == "best":
        run = reg.best(metric=args.metric, mode=args.mode)
        print(run["adapter_path"] if run else "")
    elif args.command == "list":
        for run in reg.list_runs():
            print(json.dumps(run, indent=2))


if __name__ == "__main__":
    main()
