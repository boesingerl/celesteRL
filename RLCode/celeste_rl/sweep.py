"""Summarize scaling benchmarks and select the smallest near-best cluster."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def select_winner(results: list[dict[str, Any]], tolerance: float = 0.05) -> dict[str, Any]:
    if not results:
        raise ValueError("no benchmark results were provided")
    best_rate = max(float(result["ppo"]["decisions_per_second"]) for result in results)
    candidates = [
        result for result in results
        if float(result["ppo"]["decisions_per_second"]) >= best_rate * (1 - tolerance)
    ]
    return min(candidates, key=lambda result: int(result["ppo"]["instances"]))


def summarize_sweep(root: Path, output: Path | None = None) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    for path in sorted(root.glob("instances-*/benchmark.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        record["path"] = str(path)
        records.append(record)
    winner = select_winner(records)
    summary = {
        "selection_rule": "smallest instance count within 5% of best PPO decisions/second",
        "winner_instances": int(winner["ppo"]["instances"]),
        "winner_ppo_decisions_per_second": float(winner["ppo"]["decisions_per_second"]),
        "results": records,
    }
    rendered = json.dumps(summary, indent=2, sort_keys=True) + "\n"
    print(rendered, end="")
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered, encoding="utf-8")
    return summary
