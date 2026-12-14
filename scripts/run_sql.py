#!/usr/bin/env python3
"""Run one controlled Agent Lightning Spider GRPO experiment."""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(os.environ.get("WORK_ROOT", str(Path(__file__).resolve().parents[2])))
SQL = Path(os.environ.get("SQL_ROOT", str(Path(__file__).resolve().parents[1])))
SPIDER = SQL / "vendor/agent-lightning/examples/spider"
sys.path.insert(0, str(SQL / "src"))
sys.path.insert(0, str(SPIDER))

import pandas as pd  # noqa: E402
import agentlightning as agl  # noqa: E402
from sql_agent import LitSQLAgent  # noqa: E402
from train_sql_agent import config_train_qwen  # noqa: E402

NAMES = {"r0": "sql_r0_official", "r1": "sql_r1_executable", "r2": "sql_r2_efficiency"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("variant", choices=NAMES)
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    variant = args.variant
    run = NAMES[variant] + ("_smoke" if args.smoke else "")
    seed = 42
    random.seed(seed)
    import numpy as np
    import torch
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["SQL_REWARD_VARIANT"] = variant
    os.environ["SQL_EXECUTABLE_BONUS"] = "0.075"
    os.environ["SQL_EXTRA_TURN_COST"] = "0.02"
    os.environ["SQL_MAX_GENERATION_TOKENS"] = "512"
    logs = SQL / "logs" / run
    checkpoints = SQL / "checkpoints" / run
    logs.mkdir(parents=True, exist_ok=True)
    checkpoints.mkdir(parents=True, exist_ok=True)
    os.environ["SQL_TRAJECTORY_FILE"] = str(logs / "trajectories.jsonl")

    config = config_train_qwen()
    gpu_memory_utilization = float(os.environ.get("SQL_VLLM_GPU_MEMORY_UTILIZATION", "0.20"))
    save_freq = int(os.environ.get("SQL_SAVE_FREQ", "20"))
    if not 0.1 <= gpu_memory_utilization <= 0.28 or save_freq < 1:
        raise ValueError("Invalid SQL GPU memory utilization or save frequency")
    # HAMI vGPU free-memory accounting can remain constant during profiling.
    # vLLM's supported explicit KV cap avoids that unreliable auto estimator.
    kv_cache_bytes = int(os.environ.get("SQL_VLLM_KV_CACHE_BYTES", "0"))
    if kv_cache_bytes and not 64 * 1024**2 <= kv_cache_bytes <= 512 * 1024**2:
        raise ValueError("SQL explicit KV cache must be between 64 and 512 MiB per engine")
    if kv_cache_bytes:
        config["actor_rollout_ref"]["rollout"].setdefault("engine_kwargs", {}).setdefault("vllm", {})["kv_cache_memory_bytes"] = kv_cache_bytes
    data = ROOT / "shared/datasets/spider"
    model = ROOT / "shared/models/Qwen2.5-Coder-1.5B-Instruct"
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
        "n": 4,
        "gpu_memory_utilization": gpu_memory_utilization,
        "log_prob_micro_batch_size_per_gpu": 1,
    })
    config["actor_rollout_ref"]["actor"].update({
        "ppo_mini_batch_size": 9,
        "ppo_micro_batch_size_per_gpu": 1,
    })
    config["actor_rollout_ref"]["ref"]["log_prob_micro_batch_size_per_gpu"] = 1
    config["trainer"].update({
        "n_gpus_per_node": 3,
        "project_name": "agentic_sql_rl",
        "experiment_name": run,
        "total_training_steps": 1 if args.smoke else args.steps,
        "save_freq": 1 if args.smoke else save_freq,
        "test_freq": 1 if args.smoke else args.steps,
        "default_local_dir": str(checkpoints),
        "logger": ["console", "wandb"],
        "val_before_train": False if args.smoke else True,
    })
    config.setdefault("ray_init", {})["num_cpus"] = 12
    config.setdefault("agentlightning", {})["port"] = {
        "r0": 9990, "r1": 9991, "r2": 9992,
    }[variant]
    manifest_path = SQL / "results" / "manifests" / (run + ".json")
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "project": "agentic_sql_rl",
        "run_name": run,
        "upstream_commit": "289c9ca25b9cc8de23aba597e4e6a02a3c69d3a1",
        "our_repo_commit": None,
        "model": str(model),
        "dataset": str(data),
        "seed": seed,
        "reward": variant,
        "max_generation_tokens": 512,
        "gpu_memory_utilization": gpu_memory_utilization,
        "kv_cache_memory_bytes_per_engine": kv_cache_bytes or None,
        "kv_cache_policy": "explicit_bytes; vLLM automatic profiling skipped" if kv_cache_bytes else "automatic_gpu_memory_utilization",
        "save_freq": config["trainer"]["save_freq"],
        "train_steps": config["trainer"]["total_training_steps"],
        "gpu_ids": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "start_time": datetime.now(timezone.utc).isoformat(),
        "end_time": None,
        "command": " ".join(sys.argv),
        "checkpoint": str(checkpoints),
        "log": str(logs / "train.log"),
        "status": "running",
    }
    manifest_path.write_text(json.dumps(manifest, indent=2))
    try:
        train = pd.read_parquet(data / "train_spider.parquet").to_dict(orient="records")
        val = pd.read_parquet(data / "test_dev_500.parquet").to_dict(orient="records")
        if args.smoke:
            val = val[:1]
        agent = LitSQLAgent(max_turns=3)
        algorithm = agl.VERL(config)
        trainer = agl.Trainer(n_runners=4, algorithm=algorithm, adapter={"agent_match": None})
        trainer.fit(agent, train_dataset=train, val_dataset=val)
    except Exception:
        manifest["status"] = "failed"
        raise
    else:
        manifest["status"] = "done"
    finally:
        manifest["end_time"] = datetime.now(timezone.utc).isoformat()
        manifest_path.write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
