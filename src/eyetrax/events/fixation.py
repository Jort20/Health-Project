from .preprocessing import (
    create_blink_mask,
    PreprocessingConfig,
)
from dataclasses import dataclass
import csv
from pathlib import Path
import numpy as np


@dataclass
class FixationConfig:
    """Configuration parameters for fixation detection."""

    min_duration_ms: float = 100.0
    dispersion_threshold: float = 0.04
    max_gap_ms: float = 75.0

    pre_blink_ms: float = 50.0
    post_blink_ms: float = 300.0


@dataclass
class Fixation:
    """Represents a detected fixation event."""

    start_time: float
    end_time: float
    duration_ms: float
    centroid_x: float
    centroid_y: float
    dispersion: float
    sample_count: int


def normalize_coordinates(
    x: np.ndarray,
    y: np.ndarray,
    screen_width: int,
    screen_height: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert pixel coordinates to normalized coordinates."""

    if screen_width <= 0 or screen_height <= 0:
        raise ValueError("Invalid screen dimensions.")

    return x / screen_width, y / screen_height


def calculate_dispersion(
    x: np.ndarray,
    y: np.ndarray,
) -> float:
    """Calculate spatial dispersion using the I-DT formula."""

    return float(
        (np.max(x) - np.min(x))
        + (np.max(y) - np.min(y))
    )


class FixationDetector:
    """Detect fixations using the I-DT algorithm."""

    def __init__(
        self,
        config: FixationConfig | None = None,
    ):
        self.config = config or FixationConfig()

        parameters = [
            self.config.min_duration_ms,
            self.config.dispersion_threshold,
            self.config.max_gap_ms,
        ]

        if not all(
            np.isfinite(value) and value > 0
            for value in parameters
        ):
            raise ValueError(
                "Configuration values must be finite and positive."
            )

    def detect(
        self,
        timestamps,
        x,
        y,
        screen_width: int,
        screen_height: int,
        blinks=None,
    ) -> list[Fixation]:
        """
        Detect fixation events from gaze samples.

        Parameters
        ----------
        timestamps:
            Sample timestamps in seconds.
        x, y:
            Gaze coordinates in pixels.
        screen_width, screen_height:
            Screen dimensions in pixels.
        blinks:
            Optional blink indicators (0 or 1).

        Returns
        -------
        list[Fixation]
            Detected fixation events with normalized centroids.
        """

        timestamps = np.asarray(timestamps, dtype=float)
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)

        if blinks is None:
            blinks = np.zeros(len(timestamps), dtype=float)
        else:
            blinks = np.asarray(blinks, dtype=float)

        # Validate input dimensions.
        arrays = (timestamps, x, y, blinks)

        if any(array.ndim != 1 for array in arrays):
            raise ValueError("Inputs must be one-dimensional.")

        if not (
            len(timestamps) == len(x)
            == len(y) == len(blinks)
        ):
            raise ValueError(
                "All input arrays must have the same length."
            )

        if not np.all(np.isfinite(timestamps)):
            raise ValueError("Invalid timestamps.")

        if np.any(np.diff(timestamps) <= 0):
            raise ValueError(
                "Timestamps must be strictly increasing."
            )

        # Normalize gaze coordinates.
        x, y = normalize_coordinates(
            x,
            y,
            screen_width,
            screen_height,
        )

        # Identify valid gaze samples.

        blink_mask = create_blink_mask(
            timestamps,
            blinks,
            PreprocessingConfig(
                pre_blink_ms=self.config.pre_blink_ms,
                post_blink_ms=self.config.post_blink_ms,
            ),
        )

        valid = (
            np.isfinite(x)
            & np.isfinite(y)
            & (x >= 0)
            & (x <= 1)
            & (y >= 0)
            & (y <= 1)
            & (~blink_mask)
        )

        # Split data into continuous valid segments.
        segments = self._get_valid_segments(
            timestamps,
            valid,
        )

        fixations = []

        # Detect fixations independently in each segment.
        for start, end in segments:
            segment_fixations = self._detect_segment(
                timestamps[start:end],
                x[start:end],
                y[start:end],
            )

            fixations.extend(segment_fixations)

        return fixations

    def _get_valid_segments(
        self,
        timestamps: np.ndarray,
        valid: np.ndarray,
    ) -> list[tuple[int, int]]:
        """
        Split samples at invalid data or excessive time gaps.

        Segment end indices are exclusive.
        """

        segments = []
        start = None

        max_gap_seconds = self.config.max_gap_ms / 1000.0

        for i in range(len(timestamps)):

            # End the current segment at invalid samples.
            if not valid[i]:
                if start is not None:
                    segments.append((start, i))
                    start = None

                continue

            # Start a new valid segment.
            if start is None:
                start = i
                continue

            # Split the segment when a time gap is too large.
            time_gap = timestamps[i] - timestamps[i - 1]

            if time_gap > max_gap_seconds:
                segments.append((start, i))
                start = i

        # Save the final segment.
        if start is not None:
            segments.append((start, len(timestamps)))

        return segments

    def _detect_segment(
        self,
        timestamps: np.ndarray,
        x: np.ndarray,
        y: np.ndarray,
    ) -> list[Fixation]:
        """Apply the I-DT algorithm to a valid segment."""

        fixations = []

        min_duration = self.config.min_duration_ms / 1000.0
        threshold = self.config.dispersion_threshold

        n = len(timestamps)
        start = 0

        while start < n:

            # Create a window with the minimum duration.
            end = start + 1

            while (
                end < n
                and timestamps[end - 1] - timestamps[start]
                < min_duration - 1e-6
            ):
                end += 1

            # Stop if insufficient samples remain.
            duration = timestamps[end - 1] - timestamps[start]

            if duration < min_duration - 1e-6:
                break

            # Calculate dispersion of the initial window.
            dispersion = calculate_dispersion(
                x[start:end],
                y[start:end],
            )

            # Reject the window if dispersion is too high.
            if dispersion > threshold:
                start += 1
                continue

            # Expand the window while dispersion remains valid.
            while end < n:

                new_dispersion = calculate_dispersion(
                    x[start:end + 1],
                    y[start:end + 1],
                )

                if new_dispersion > threshold:
                    break

                end += 1
                dispersion = new_dispersion

            # Create the fixation event.
            fixation = Fixation(
                start_time=float(timestamps[start]),
                end_time=float(timestamps[end - 1]),
                duration_ms=float(
                    (timestamps[end - 1] - timestamps[start])
                    * 1000.0
                ),
                centroid_x=float(np.mean(x[start:end])),
                centroid_y=float(np.mean(y[start:end])),
                dispersion=dispersion,
                sample_count=end - start,
            )

            fixations.append(fixation)

            # Continue from the first unused sample.
            start = end

        return fixations


def save_fixations_from_csv(
    gaze_csv_path,
    screen_width: int,
    screen_height: int,
    config: FixationConfig | None = None,
    coordinate_source: str = "raw",
) -> Path:
    """Detect fixations from a recorded gaze CSV and save the results."""

    gaze_csv_path = Path(gaze_csv_path)
    config = config or FixationConfig()

    if coordinate_source not in ("raw", "smooth"):
        raise ValueError("Invalid coordinate source.")

    x_column = f"x_{coordinate_source}"
    y_column = f"y_{coordinate_source}"

    timestamps = []
    x = []
    y = []
    blinks = []

    def parse_value(value):
        if value is None or value.strip() == "":
            return np.nan

        return float(value)

    # Read recorded gaze data.
    with gaze_csv_path.open("r", newline="") as file:
        reader = csv.DictReader(file)

        for row in reader:
            timestamps.append(float(row["timestamp"]))
            x.append(parse_value(row[x_column]))
            y.append(parse_value(row[y_column]))
            blinks.append(parse_value(row["blink"]))

    # Detect fixation events.
    detector = FixationDetector(config)

    fixations = detector.detect(
        timestamps=timestamps,
        x=x,
        y=y,
        screen_width=screen_width,
        screen_height=screen_height,
        blinks=blinks,
    )

    # Use the same session identifier as the gaze CSV.
    fixation_csv_path = gaze_csv_path.with_name(
        gaze_csv_path.name.replace(
            "gaze_data_", "fixation_data_", 1
        )
    )

    if fixation_csv_path == gaze_csv_path:
        raise ValueError("Unexpected gaze filename.")

    session_start = timestamps[0] if timestamps else 0.0

    # Save fixation events.
    with fixation_csv_path.open("w", newline="") as file:
        writer = csv.writer(file)

        writer.writerow([
            "fixation_id",
            "start_time",
            "end_time",
            "start_elapsed_s",
            "end_elapsed_s",
            "duration_ms",
            "centroid_x",
            "centroid_y",
            "centroid_x_norm",
            "centroid_y_norm",
            "dispersion",
            "sample_count",
            "screen_width",
            "screen_height",
            "coordinate_source",
            "min_duration_ms",
            "dispersion_threshold",
            "max_gap_ms",
        ])

        for fixation_id, fixation in enumerate(fixations, start=1):
            writer.writerow([
                fixation_id,
                fixation.start_time,
                fixation.end_time,
                fixation.start_time - session_start,
                fixation.end_time - session_start,
                fixation.duration_ms,
                fixation.centroid_x * screen_width,
                fixation.centroid_y * screen_height,
                fixation.centroid_x,
                fixation.centroid_y,
                fixation.dispersion,
                fixation.sample_count,
                screen_width,
                screen_height,
                coordinate_source,
                config.min_duration_ms,
                config.dispersion_threshold,
                config.max_gap_ms,
            ])

    print(f"[fixation] Detected {len(fixations)} fixations.")
    print(f"[fixation] Saved to {fixation_csv_path}")

    return fixation_csv_path
