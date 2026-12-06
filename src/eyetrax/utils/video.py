"""OpenCV webcam capture and fullscreen display window utilities for EyeTrax.

This module provides helper functions and context managers for opening webcam
devices (with automatic fallback from index 0 to 1 and MJPG 720p60 defaults),
managing fullscreen OpenCV windows safely, and iterating continuously over
incoming video frames.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

import cv2
import numpy as np


def _configure_camera(
    cap: cv2.VideoCapture,
    width: int,
    height: int,
    fps: int,
) -> cv2.VideoCapture:
    """Configure MJPG codec, resolution, and framerate on an opened camera."""
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    actual_fps = cap.get(cv2.CAP_PROP_FPS)
    print(f"Camera actief: {actual_w}x{actual_h} @ {actual_fps:.0f} FPS")
    return cap


def open_camera(
    index: int = 0,
    width: int = 1280,
    height: int = 720,
    fps: int = 60,
) -> cv2.VideoCapture:
    """Open an OpenCV VideoCapture device by index with fallback support.

    If opening device `0` fails (common when virtual or secondary cameras shift
    indices), this function automatically attempts to open device `1`.

    Args:
        index: Camera device index to open (default 0).
        width: Requested frame width in pixels (default 1280).
        height: Requested frame height in pixels (default 720).
        fps: Requested framerate (default 60).

    Returns:
        An opened and configured `cv2.VideoCapture` instance.

    Raises:
        RuntimeError: If the requested camera (and fallback, when applicable) cannot be opened.
    """
    cap = cv2.VideoCapture(index)
    if cap.isOpened():
        return _configure_camera(cap, width, height, fps)

    cap.release()
    # Fall back to device 1 when default primary webcam index 0 is unavailable
    if index == 0:
        cap = cv2.VideoCapture(1)
        if cap.isOpened():
            return _configure_camera(cap, width, height, fps)
        cap.release()
        raise RuntimeError("cannot open camera 0 (fallback to camera 1 also failed)")

    raise RuntimeError(f"cannot open camera {index}")


@contextmanager
def fullscreen(name: str) -> Iterator[None]:
    """Context manager that creates and automatically destroys a fullscreen OpenCV window.

    Args:
        name: Window title identifier used by `cv2.imshow`.

    Yields:
        Control to the caller while the fullscreen window remains active.
    """
    cv2.namedWindow(name, cv2.WND_PROP_FULLSCREEN)
    cv2.setWindowProperty(name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    try:
        yield
    finally:
        cv2.destroyWindow(name)


@contextmanager
def camera(
    index: int = 0,
    width: int = 1280,
    height: int = 720,
    fps: int = 60,
) -> Iterator[cv2.VideoCapture]:
    """Context manager yielding an opened `cv2.VideoCapture` and releasing it on exit.

    Args:
        index: Camera device index passed to `open_camera`.
        width: Requested frame width in pixels (default 1280).
        height: Requested frame height in pixels (default 720).
        fps: Requested framerate (default 60).

    Yields:
        Active `cv2.VideoCapture` instance.
    """
    cap = open_camera(index, width=width, height=height, fps=fps)
    try:
        yield cap
    finally:
        cap.release()


def iter_frames(cap: cv2.VideoCapture) -> Iterator[np.ndarray]:
    """Infinite generator that continuously reads and yields valid BGR frames.

    Args:
        cap: Active `cv2.VideoCapture` instance.

    Yields:
        Successive non-empty BGR video frames as NumPy arrays.
    """
    while True:
        ok, frame = cap.read()
        # Skip dropped or empty frames without terminating the stream loop
        if not ok:
            continue
        yield frame
