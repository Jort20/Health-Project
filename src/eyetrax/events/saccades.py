
from dataclasses import dataclass
import csv
from pathlib import Path

import numpy as np


@dataclass
class SaccadeConfig:
    """Configuration parameters for velocity-based saccade detection."""

    velocity_threshold: float = 1.0
    min_duration_ms: float = 16.67
    max_duration_ms: float = 100.0
    min_amplitude: float = 0.005
    max_gap_ms: float = 75.0


@dataclass
class Saccade:
    """Represents a detected saccade event."""

    start_time: float
    end_time: float
    duration_ms: float

    start_x: float
    start_y: float
    end_x: float
    end_y: float

    amplitude: float
    amplitude_px: float
    velocity: float
    peak_velocity: float
    angle_deg: float


class SaccadeDetector:
    """Detect saccades using the velocity-threshold (I-VT) method."""

    def __init__(
        self,
        config: SaccadeConfig | None = None,
    ):
        self.config = config or SaccadeConfig()

        parameters = [
            self.config.velocity_threshold,
            self.config.min_duration_ms,
            self.config.max_duration_ms,
            self.config.min_amplitude,
            self.config.max_gap_ms,
        ]

        if not all(
            np.isfinite(value) and value > 0
            for value in parameters
        ):
            raise ValueError(
                "Configuration values must be finite and positive."
            )

        if self.config.min_duration_ms >= self.config.max_duration_ms:
            raise ValueError(
                "min_duration_ms must be smaller than max_duration_ms."
            )

    def detect(
        self,
        timestamps,
        x,
        y,
        screen_width: int,
        screen_height: int,
        blinks=None,
    ) -> list[Saccade]:
        """
        Detect saccades directly from gaze samples.

        Coordinates must be in pixels.
        Velocity threshold is expressed in screen diagonals per second.
        """

        if screen_width <= 0 or screen_height <= 0:
            raise ValueError("Invalid screen dimensions.")

        timestamps = np.asarray(timestamps, dtype=float)
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)

        if blinks is None:
            blinks = np.zeros(len(timestamps), dtype=bool)
        else:
            blinks = np.asarray(blinks, dtype=bool)

        if any(
            array.ndim != 1
            for array in (timestamps, x, y, blinks)
        ):
            raise ValueError("Inputs must be one-dimensional.")

        if not (
            len(timestamps) == len(x) == len(y) == len(blinks)
        ):
            raise ValueError("Input lengths must match.")

        if not np.all(np.isfinite(timestamps)):
            raise ValueError("Invalid timestamps.")

        if np.any(np.diff(timestamps) <= 0):
            raise ValueError(
                "Timestamps must be strictly increasing."
            )

        diag = float(np.hypot(screen_width, screen_height))

        valid = (
            np.isfinite(x)
            & np.isfinite(y)
            & (x >= 0)
            & (x <= screen_width)
            & (y >= 0)
            & (y <= screen_height)
            & (~blinks)
        )

        # Split data into continuous valid segments.
        segments = []
        start = None
        max_gap_s = self.config.max_gap_ms / 1000.0

        for i in range(len(timestamps)):
            if not valid[i]:
                if start is not None:
                    segments.append((start, i))
                    start = None
                continue

            if start is None:
                start = i
                continue

            if timestamps[i] - timestamps[i - 1] > max_gap_s:
                segments.append((start, i))
                start = i

        if start is not None:
            segments.append((start, len(timestamps)))

        saccades = []

        for seg_start, seg_end in segments:
            t = timestamps[seg_start:seg_end]
            sx = x[seg_start:seg_end]
            sy = y[seg_start:seg_end]

            if len(t) < 2:
                continue

            # Calculate velocity between consecutive gaze samples.
            dt = np.diff(t)

            dx = np.diff(sx)
            dy = np.diff(sy)

            distance_px = np.hypot(dx, dy)

            speed_px_s = distance_px / dt
            speed = speed_px_s / diag

            # Identify samples exceeding the velocity threshold.
            moving = speed >= self.config.velocity_threshold

            # Find consecutive groups of high-velocity intervals.
            indices = np.flatnonzero(moving)

            if len(indices) == 0:
                continue

            groups = np.split(
                indices,
                np.where(np.diff(indices) > 1)[0] + 1,
            )

            for group in groups:
                first = int(group[0])
                last = int(group[-1]) + 1

                start_time = float(t[first])
                end_time = float(t[last])

                duration_s = end_time - start_time
                duration_ms = duration_s * 1000.0

                if not (
                    self.config.min_duration_ms
                    <= duration_ms
                    <= self.config.max_duration_ms
                ):
                    continue

                dx_total = float(sx[last] - sx[first])
                dy_total = float(sy[last] - sy[first])

                amplitude_px = float(
                    np.hypot(dx_total, dy_total)
                )
                amplitude = amplitude_px / diag

                if amplitude < self.config.min_amplitude:
                    continue

                mean_velocity = amplitude / duration_s

                peak_velocity = float(
                    np.max(speed[first:last])
                )

                angle_deg = float(
                    np.degrees(
                        np.arctan2(dy_total, dx_total)
                    )
                )

                saccades.append(
                    Saccade(
                        start_time=start_time,
                        end_time=end_time,
                        duration_ms=duration_ms,
                        start_x=float(sx[first]),
                        start_y=float(sy[first]),
                        end_x=float(sx[last]),
                        end_y=float(sy[last]),
                        amplitude=amplitude,
                        amplitude_px=amplitude_px,
                        velocity=mean_velocity,
                        peak_velocity=peak_velocity,
                        angle_deg=angle_deg,
                    )
                )

        return saccades


def save_saccades_from_csv(
    gaze_csv_path,
    screen_width: int,
    screen_height: int,
    config: SaccadeConfig | None = None,
    coordinate_source: str = "raw",
) -> Path:
    """Detect saccades directly from a gaze CSV and save the results."""

    gaze_csv_path = Path(gaze_csv_path)
    config = config or SaccadeConfig()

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

    with gaze_csv_path.open("r", newline="") as file:
        reader = csv.DictReader(file)

        for row in reader:
            timestamps.append(float(row["timestamp"]))
            x.append(parse_value(row[x_column]))
            y.append(parse_value(row[y_column]))
            blinks.append(bool(int(float(row["blink"]))))

    detector = SaccadeDetector(config)

    saccades = detector.detect(
        timestamps=timestamps,
        x=x,
        y=y,
        screen_width=screen_width,
        screen_height=screen_height,
        blinks=blinks,
    )

    saccade_csv_path = gaze_csv_path.with_name(
        gaze_csv_path.name.replace(
            "gaze_data_", "saccade_data_", 1
        )
    )

    if saccade_csv_path == gaze_csv_path:
        raise ValueError("Unexpected gaze filename.")

    with saccade_csv_path.open("w", newline="") as file:
        writer = csv.writer(file)

        writer.writerow([
            "saccade_id",
            "start_time",
            "end_time",
            "duration_ms",
            "start_x",
            "start_y",
            "end_x",
            "end_y",
            "amplitude",
            "amplitude_px",
            "velocity",
            "peak_velocity",
            "angle_deg",
            "coordinate_source",
        ])

        for saccade_id, saccade in enumerate(saccades, start=1):
            writer.writerow([
                saccade_id,
                saccade.start_time,
                saccade.end_time,
                saccade.duration_ms,
                saccade.start_x,
                saccade.start_y,
                saccade.end_x,
                saccade.end_y,
                saccade.amplitude,
                saccade.amplitude_px,
                saccade.velocity,
                saccade.peak_velocity,
                saccade.angle_deg,
                coordinate_source,
            ])

    print(f"[saccade] Detected {len(saccades)} saccades.")
    print(f"[saccade] Coordinate source: {coordinate_source}")
    print(f"[saccade] Saved to {saccade_csv_path}")

    return saccade_csv_path
