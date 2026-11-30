from dataclasses import dataclass

import numpy as np


@dataclass
class PreprocessingConfig:
    """Configuration for blink-related preprocessing."""

    pre_blink_ms: float = 50.0
    post_blink_ms: float = 300.0


def create_blink_mask(
    timestamps,
    blinks,
    config: PreprocessingConfig | None = None,
) -> np.ndarray:
    """
    Return a boolean mask identifying samples that
    should be excluded due to blinks and recovery.

    True = excluded sample
    False = unaffected sample

    Timestamps must be in seconds.
    """

    config = config or PreprocessingConfig()

    timestamps = np.asarray(timestamps, dtype=float)
    blinks = np.asarray(blinks, dtype=float)

    if timestamps.ndim != 1 or blinks.ndim != 1:
        raise ValueError("Inputs must be one-dimensional.")

    if len(timestamps) != len(blinks):
        raise ValueError("Input lengths must match.")

    if not np.all(np.isfinite(timestamps)):
        raise ValueError("Invalid timestamps.")

    if np.any(np.diff(timestamps) <= 0):
        raise ValueError("Timestamps must be strictly increasing.")

    padding = [config.pre_blink_ms, config.post_blink_ms]

    if not all(np.isfinite(v) and v >= 0 for v in padding):
        raise ValueError("Padding must be finite and non-negative.")

    if not np.all(np.isin(blinks, [0, 1])):
        raise ValueError("Blink values must be 0 or 1.")

    mask = np.zeros(len(timestamps), dtype=bool)

    pre_seconds = config.pre_blink_ms / 1000.0
    post_seconds = config.post_blink_ms / 1000.0

    blink_indices = np.flatnonzero(blinks == 1)

    for index in blink_indices:
        start_time = timestamps[index] - pre_seconds
        end_time = timestamps[index] + post_seconds

        mask |= (
            (timestamps >= start_time)
            & (timestamps <= end_time)
        )

    return mask