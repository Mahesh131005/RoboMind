"""Input validation and safety-guard helpers for RoboMind AI Stage 8 dashboard."""

from __future__ import annotations

import re

_MIN_SEED = 0
_MAX_SEED = 2_147_483_647


def validate_instruction_text(text: str | None) -> tuple[bool, str | None]:
    """Validate a natural-language instruction before invoking Stage 3/4/7 planning."""
    if text is None:
        return False, "Instruction cannot be empty."
    cleaned = text.strip()
    if not cleaned:
        return False, "Enter a natural-language manipulation instruction first."
    if len(cleaned) > 300:
        return False, "Instruction exceeds 300 characters; shorten the command."
    if not re.search(r"[A-Za-z]", cleaned):
        return False, "Instruction must contain English words describing an object or action."
    return True, None


def validate_experiment_params(
    num_trials: int,
    seed_start: int,
) -> tuple[bool, str | None]:
    """Validate bounded experiment runner parameters from Page 6."""
    if not isinstance(num_trials, int) or num_trials < 1 or num_trials > 20:
        return False, "Number of trials per run must be between 1 and 20."
    if not isinstance(seed_start, int) or seed_start < _MIN_SEED or seed_start > _MAX_SEED:
        return False, f"Random seed start must be between {_MIN_SEED} and {_MAX_SEED}."
    return True, None
