#!/usr/bin/env python3
"""Validate one final SQL checkpoint at a specified maximum agent turn budget."""
from __future__ import annotations
import argparse
import json
import os
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(os.environ.get("WORK_ROOT", str(Path(__file__).resolve().parents[2])))
A = Path(os.environ.get("SQL_ROOT", str(Path(__file__).resolve().parents[1])))
sys.path.insert(0, str(A / "src"))
sys.path.insert(0, str(A / "vendor/agent-lightning/examples/spider"))

import agentlightning as agl
import pandas as pd
from sql_agent import LitSQLAgent
from train_sql_agent import config_train_qwen

NAMES = {"r0": "sql_r0_official", "r1": "sql_r1_executable", "r2": "sql_r2_efficiency"}

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("variant", choices=NAMES)
    parser.add_argument("max_turns", type=int, choices=(1, 2, 3, 4))
    args = parser.parse_args()
    seed = 42
    random.seed(seed)
    import numpy as np
    import torch
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["SQL_REWARD_VARIANT"] = args.variant
    os.environ["SQL_EXECUTABLE_BONUS"] = "0.075"
    os.environ["SQL_EXTRA_TURN_COST"] = "0.02"
    os.environ["SQL_MAX_GENERATION_TOKENS"] = "512"
    name = f"sql_{args.variant}_max_turns_{args.max_turns}_eval"
    log_dir = A / "logs" / name
    log_dir.mkdir(parents=True, exist_ok=True)
    (A / "checkpoints" / name).mkdir(parents=True, exist_ok=True)
    trajectory = log_dir / "trajectories.jsonl"
    if trajectory.exists():
        raise RuntimeError(f"Refusing to mix evaluation trajectories: {trajectory}")
    os.environ["SQL_TRAJECTORY_FILE"] = str(trajectory)
    source = A / "checkpoints" / NAMES[args.variant] / "global_step_120"
    if not (source / "data.pt").is_file():
        raise RuntimeError(f"Final checkpoint missing: {source}")
    data = ROOT / "shared/datasets/spider"
    model = ROOT / "shared/models/Qwen2.5-Coder-1.5B-Instruct"
    config = config_train_qwen()
    config["data"].update({
        "train_files": str(data / "train_spider.parquet"),
        "val_files": str(data / "test_dev_500.parquet"),
        "train_batch_size": 9,
        "seed": seed,
        "max_prompt_length": 2048,
        "max_response_length": 768,
    })
    config["actor_rollout_ref"]["model"]["path"] = str(model)
    config["actor_rollout_ref"]["rollout"].update({
        "n": 4, "gpu_memory_utilization": 0.20,
        "log_prob_micro_batch_size_per_gpu": 1,
    })
    config["actor_rollout_ref"]["actor"].update({
        "ppo_mini_batch_size": 9, "ppo_micro_batch_size_per_gpu": 1,
    })
    config["actor_rollout_ref"]["ref"]["log_prob_micro_batch_size_per_gpu"] = 1
    config["trainer"].update({
        "n_gpus_per_node": 3, "project_name": "agentic_sql_rl",
        "experiment_name": name, "total_training_steps": 121,
        "save_freq": -1, "test_freq": -1,
        "default_local_dir": str(A / "checkpoints" / name),
        "resume_mode": "resume_path", "resume_from_path": str(source),
        "del_local_ckpt_after_load": False,
        "logger": ["console"], "val_before_train": True, "val_only": True,
    })
    config.setdefault("ray_init", {})["num_cpus"] = 12
    config.setdefault("agentlightning", {})["port"] = 10000 + args.max_turns
    manifest_path = A / "results" / "manifests" / f"{name}.json"
    if manifest_path.exists():
        raise RuntimeError(f"Evaluation manifest already exists: {manifest_path}")
    manifest = {
        "project": "agentic_sql_rl", "run_name": name, "variant": args.variant,
        "max_turns": args.max_turns, "seed": seed, "model": str(model),
        "dataset": str(data / "test_dev_500.parquet"),
        "source_checkpoint": str(source), "train_steps": 0,
        "gpu_ids": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "start_time": datetime.now(timezone.utc).isoformat(), "end_time": None,
        "trajectory": str(trajectory), "log": str(log_dir / "eval.log"),
        "status": "running",
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    try:
        train = pd.read_parquet(data / "train_spider.parquet").to_dict(orient="records")
        val = pd.read_parquet(data / "test_dev_500.parquet").to_dict(orient="records")
        if len(val) != 500 or len({(x["db_id"], x["question"]) for x in val}) != 500:
            raise RuntimeError("Expected fixed 500 unique held-out SQL questions")
        algorithm = agl.VERL(config)
        trainer = agl.Trainer(n_runners=4, algorithm=algorithm, adapter={"agent_match": None})
        trainer.fit(LitSQLAgent(max_turns=args.max_turns), train_dataset=train, val_dataset=val)
        if not trajectory.is_file():
            raise RuntimeError("Validation produced no trajectory file")
        manifest["status"] = "done"
    except Exception:
        manifest["status"] = "failed"
        raise
    finally:
        manifest["end_time"] = datetime.now(timezone.utc).isoformat()
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

if __name__ == "__main__":
    main()
