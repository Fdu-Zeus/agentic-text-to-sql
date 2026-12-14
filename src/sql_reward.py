"""Small configurable reward variants for the Agent Lightning Spider agent."""

from __future__ import annotations

import os


def execution_succeeded(execution: str) -> bool:
    """LangChain's SQL tool reports execution failures with an Error prefix."""
    return not execution.lstrip().startswith("Error:")


def compute_reward(outcome: float, executable: bool, turns: int) -> float:
    variant = os.getenv("SQL_REWARD_VARIANT", "r0").lower()
    bonus = float(os.getenv("SQL_EXECUTABLE_BONUS", "0.075"))
    turn_cost = float(os.getenv("SQL_EXTRA_TURN_COST", "0.02"))
    if variant == "r0":
        return outcome
    if variant == "r1":
        return outcome + bonus * float(executable)
    if variant == "r2":
        return outcome + bonus * float(executable) - turn_cost * max(0, turns - 1)
    raise ValueError(f"Unknown SQL_REWARD_VARIANT: {variant}")
