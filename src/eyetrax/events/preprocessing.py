from dataclasses import dataclass

import numpy as np


@dataclass
class PreprocessingConfig:
    """Configuration for blink-related preprocessing."""

    pre_blink_ms: float = 50.0
    post_blink_ms: float = 300.0


def remove_duplicate_timestamps(
    timestamps,
    x,
    y,
    blinks,
    screen_width: int,
    screen_height: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Keep one sample per timestamp without changing times or the raw CSV.

    Prefer a blink, then a valid in-screen gaze sample, then the first
    sample. Within the same priority, keep the first recorded sample.
    Reject backwards or non-finite timestamps instead of hiding them.
    """
    timestamps = np.asarray(timestamps, dtype=float)
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    if blinks is None:
        blinks = np.zeros_like(timestamps)
    else:
        blinks = np.asarray(blinks, dtype=float)

    arrays = (timestamps, x, y, blinks)
    if any(array.ndim != 1 for array in arrays):
        raise ValueError("Inputs must be one-dimensional.")

    if not (len(timestamps) == len(x) == len(y) == len(blinks)):
        raise ValueError("Input lengths must match.")

    if screen_width <= 0 or screen_height <= 0:
        raise ValueError("Invalid screen dimensions.")

    if not np.all(np.isfinite(timestamps)):
        raise ValueError("Invalid timestamps.")

    if not np.all(np.isin(blinks, [0, 1])):
        raise ValueError("Blink values must be 0 or 1.")

    differences = np.diff(timestamps)
    if np.any(differences < 0):
        raise ValueError("Timestamps must be strictly increasing.")

    duplicate_indices = np.flatnonzero(differences == 0)
    if duplicate_indices.size == 0:
        return arrays

    valid_gaze = (
        np.isfinite(x)
        & np.isfinite(y)
        & (x >= 0)
        & (x <= screen_width)
        & (y >= 0)
        & (y <= screen_height)
    )

    keep = np.ones(len(timestamps), dtype=bool)

    # Each run of equal adjacent timestamps represents one duplicate group.
    groups = np.split(
        duplicate_indices,
        np.flatnonzero(np.diff(duplicate_indices) > 1) + 1,
    )

    for group in groups:
        start = int(group[0])
        end = int(group[-1]) + 2
        blink_indices = np.flatnonzero(blinks[start:end] == 1)
        valid_indices = np.flatnonzero(valid_gaze[start:end])

        if blink_indices.size:
            selected = start + int(blink_indices[0])
        elif valid_indices.size:
            selected = start + int(valid_indices[0])
        else:
            selected = start

        keep[start:end] = False
        keep[selected] = True

    removed = len(timestamps) - int(np.count_nonzero(keep))
    print(
        f"[preprocessing] Removed {removed} duplicate timestamp samples."
    )

    return timestamps[keep], x[keep], y[keep], blinks[keep]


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