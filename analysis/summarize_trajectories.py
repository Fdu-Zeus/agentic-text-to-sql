"""Aggregate the final complete Spider validation runs without exporting examples."""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, deque
from pathlib import Path

VARIANTS = ("r0", "r1", "r2")
FLAGS = ("first_correct", "final_correct", "final_executable")
OUTCOME = ("variant", *FLAGS, "turns", "tool_calls", "reward", "count")
PAIR = ("metric", *VARIANTS, "count")


def summarize(rows: list[dict], variant: str, step: int) -> dict:
    """Weight each outcome by its frequency. Rates use the full split unless specified."""
    group = [row for row in rows if row["variant"] == variant]

    def total(condition):
        return sum(row["count"] for row in group if condition(row))

    n = sum(row["count"] for row in group)
    if not n:
        raise ValueError(f"Missing data for {variant}")
    first = total(lambda r: r["first_correct"])
    final = total(lambda r: r["final_correct"])
    valid = total(lambda r: r["final_executable"])
    attempts = total(lambda r: not r["first_correct"] and r["turns"] > 1)
    fixes = total(lambda r: not r["first_correct"] and r["turns"] > 1 and r["final_correct"])
    losses = total(lambda r: r["first_correct"] and not r["final_correct"])
    return {
        "model": variant,
        "heldout_n": n,
        "execution_accuracy": final / n,
        "valid_sql_rate": valid / n,
        "first_sql_accuracy": first / n,
        "first_wrong_n": n - first,
        "attempted_correction_n": attempts,
        "corrected_after_rewrite_n": fixes,
        "correction_success_rate": fixes / (n - first) if n != first else None,
        "avg_turns": sum(r["turns"] * r["count"] for r in group) / n,
        "avg_tool_calls": sum(r["tool_calls"] * r["count"] for r in group) / n,
        "final_correct_count": final,
        "executable_count": valid,
        "first_correct_count": first,
        "first_correct_to_final_wrong_count": losses,
        "final_checkpoint_step": step,
    }


def last_pass(path: Path, variant: str, size: int) -> dict:
    """Accept logs containing only complete validation passes and any training rows."""
    selected = deque(maxlen=size)
    n = 0
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            if row["mode"] == "val":
                if row["reward_variant"] != variant:
                    raise ValueError(f"{variant}: mixed reward variants")
                selected.append(row)
                n += 1
    if not n or n % size:
        raise ValueError(f"{variant}: expected whole passes of {size} rows, got {n}")
    indexed = {(row["db_id"], row["question"]): row for row in selected}
    if len(indexed) != size:
        raise ValueError(f"{variant}: duplicate questions in final pass")
    return indexed


def aggregate(logs: dict) -> tuple[Counter, Counter]:
    """Join on question identity locally, then keep only counts of numeric outcomes."""
    outcomes, pairs = Counter(), Counter()
    keys = logs["r0"].keys()
    for variant in VARIANTS:
        if keys != logs[variant].keys():
            raise ValueError(f"{variant}: different validation subset")
        for row in logs[variant].values():
            if any(row[k] not in (0, 1) for k in FLAGS):
                raise ValueError(f"{variant}: invalid correctness or execution flag")
            flags = tuple(int(row[k]) for k in FLAGS)
            outcome = (variant, *flags, int(row["turns"]), int(row["tool_calls"]),
                       format(float(row["reward"]), ".3f"))
            outcomes[outcome] += 1
    for metric in FLAGS[1:]:
        for key in keys:
            pairs[metric, *(int(logs[v][key][metric]) for v in VARIANTS)] += 1
    return outcomes, pairs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for variant in VARIANTS:
        parser.add_argument(f"--{variant}", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="A new directory")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    profile = json.loads((root / "configs/training_profile.json").read_text(encoding="utf-8"))
    logs = {v: last_pass(getattr(args, v), v, profile["fixed_evaluation_rows"]) for v in VARIANTS}
    outcomes, pairs = aggregate(logs)
    args.output.mkdir(parents=True, exist_ok=False)
    for name, keys, counts in [("outcomes", OUTCOME, outcomes), ("paired", PAIR, pairs)]:
        with (args.output / f"{name}.csv").open("x", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(keys)
            for key, count in sorted(counts.items()):
                writer.writerow([*key, count])


if __name__ == "__main__":
    main()
