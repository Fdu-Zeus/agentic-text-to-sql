"""Verify public metrics and reward calculations without a model, GPU or database."""
from __future__ import annotations

import csv
import json
import math
import os
import sys
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from analysis.summarize_trajectories import FLAGS, OUTCOME, PAIR, VARIANTS, summarize
from src.sql_reward import compute_reward, execution_succeeded


def check(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def read_json(path: str):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def read_csv(path: str, columns=None) -> list[dict]:
    with (ROOT / path).open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if columns:
            check(tuple(reader.fieldnames or []) == tuple(columns), f"{path}: unexpected columns")
        rows = list(reader)
    for row in rows:
        check(None not in row and None not in row.values(), f"{path}: malformed row")
        for key, value in row.items():
            if key not in {"variant", "metric", "model"}:
                row[key] = float(value) if key == "reward" or not columns else int(value)
    return rows


def verify_outcomes(rows: list[dict], profile: dict) -> None:
    rewards = read_json("configs/rewards.json")
    check(execution_succeeded("[]") and not execution_succeeded("  Error: failed"), "SQL tool status")
    for row in rows:
        variant = row["variant"]
        check(variant in VARIANTS and row["count"] > 0, "Unexpected variant or count")
        check(all(row[k] in (0, 1) for k in FLAGS), "Non-binary flag")
        turns = row["turns"]
        check(1 <= turns <= profile["max_turns"] and turns == row["tool_calls"], "Invalid turn count")
        if turns == 1:
            check(row["first_correct"] == row["final_correct"], "Single-turn mismatch")
        coefficients = rewards[variant]
        expected = (row["final_correct"] * coefficients["outcome"]
                    + row["final_executable"] * coefficients["executable_bonus"]
                    - (turns - 1) * coefficients["extra_turn_cost"])
        with patch.dict(os.environ, {"SQL_REWARD_VARIANT": variant}, clear=True):
            reward = compute_reward(row["final_correct"], bool(row["final_executable"]), turns)
        check(math.isclose(expected, row["reward"], abs_tol=1e-10)
              and math.isclose(reward, expected, abs_tol=1e-10), f"{variant}: reward mismatch")


def check_pairs(summary: dict, n: int) -> None:
    pairs = read_csv("results/paired.csv", PAIR)
    check(all(r["metric"] in FLAGS[1:] and r["count"] > 0 for r in pairs), "Invalid paired row")
    check(all(r[v] in (0, 1) for r in pairs for v in VARIANTS), "Non-binary paired flag")
    for metric, field in [("final_correct", "final_correct_count"), ("final_executable", "executable_count")]:
        rows = [r for r in pairs if r["metric"] == metric]
        check(sum(r["count"] for r in rows) == n, f"{metric}: paired size")
        for variant in VARIANTS:
            total = sum(r["count"] * r[variant] for r in rows)
            check(total == summary[variant][field], f"{metric}: marginal count differs")
        wins = sum(r["count"] for r in rows if r["r1"] > r["r0"])
        losses = sum(r["count"] for r in rows if r["r1"] < r["r0"])
        discordant = wins + losses
        tail = sum(math.comb(discordant, k) for k in range(min(wins, losses) + 1))
        p = min(1.0, 2 * tail / 2 ** discordant)
        print(f"R1 vs R0, {metric}: +{wins} / -{losses}, exact McNemar p={p:.6g}")


def main() -> None:
    profile = read_json("configs/training_profile.json")
    rows = read_csv("results/outcomes.csv", OUTCOME)
    verify_outcomes(rows, profile)
    n = profile["fixed_evaluation_rows"]
    summary = {v: summarize(rows, v, profile["training_updates"]) for v in VARIANTS}
    for v, metrics in summary.items():
        check(metrics["heldout_n"] == n, f"{v}: wrong denominator")
        print(f"{v.upper()}  first={metrics['first_correct_count']}  final={metrics['final_correct_count']}"
              f"  executable={metrics['executable_count']}  avg_turns={metrics['avg_turns']:.3f}")
    base = "results/completed/sql_r0_r1_r2_final"
    original = read_json(base + ".json")
    check(original["heldout_n"] == n, "Wrong JSON denominator")
    check(list(summary.values()) == original["metrics"], "Summary differs from JSON")
    check(list(summary.values()) == read_csv(base + ".csv"), "Summary differs from CSV")
    check_pairs(summary, n)
    print(f"OK: {len(rows)} grouped outcomes, {n * len(VARIANTS)} evaluations, CSV/JSON and rewards agree.")


if __name__ == "__main__":
    main()
