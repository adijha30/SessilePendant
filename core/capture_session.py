"""
core.capture_session
====================

Session-folder + frame-saving for the live-camera capture workflow.

A session corresponds to one "Start live camera" → "Stop camera" cycle.
The folder is created LAZILY on the first save, so opening the camera
without ever capturing leaves no empty directory on disk.

Folder layout
-------------
    captures/
        run_2026-05-04_14-32-15/
            capture_0001_2026-05-04_14-32-20.png
            capture_0002_2026-05-04_14-32-25.png
            ...
"""

import os
from datetime import datetime
from pathlib import Path

import cv2


class CaptureSession:
    def __init__(self, base_dir="captures"):
        self.base_dir = Path(base_dir)
        self.run_dir = None
        self.counter = 0
        self.frames = []   # list of (path_str, timestamp_str)

    # ------------------------------------------------------------------
    def _ensure_run_dir(self):
        """Create the run folder on first use."""
        if self.run_dir is None:
            # Millisecond precision in the folder name eliminates collisions
            # if the camera is stopped and restarted within the same second.
            stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f")[:-3]
            self.run_dir = self.base_dir / f"run_{stamp}"
            self.run_dir.mkdir(parents=True, exist_ok=True)
        return self.run_dir

    def save_frame(self, frame_bgr):
        """Save a BGR frame into the current run folder.

        Returns
        -------
        (path_str, timestamp_str, index)
        """
        self._ensure_run_dir()
        self.counter += 1
        stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        filename = f"capture_{self.counter:04d}_{stamp}.png"
        path = self.run_dir / filename
        cv2.imwrite(str(path), frame_bgr)
        self.frames.append((str(path), stamp))
        return str(path), stamp, self.counter

    def reset(self):
        """Begin a new run on next save (called when camera is (re)started)."""
        self.run_dir = None
        self.counter = 0
        self.frames = []

    # ------------------------------------------------------------------
    # Folder-upload mode
    # ------------------------------------------------------------------
    # When the user "uploads a folder" of images, the captures session is
    # repurposed: ``run_dir`` is set to the uploaded folder itself (so that
    # batch-analysis CSVs land next to the source images), and ``frames`` is
    # populated by walking the folder in sorted-by-filename order. No images
    # are copied or rewritten — the strip references them in place.
    _IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

    def load_from_folder(self, folder_path):
        """Adopt ``folder_path`` as the current run, scanning it for images.

        Returns a list of ``(path, timestamp_str)`` for every image found.
        """
        self.reset()
        folder = Path(folder_path)
        if not folder.is_dir():
            return []
        # Sort alphabetically — most experimental image dumps name frames
        # like ``frame_0001.png`` or ``2026-05-04T14-32-15.jpg`` and sort
        # naturally into the intended sequence.
        files = sorted(
            (p for p in folder.iterdir()
             if p.is_file() and p.suffix.lower() in self._IMG_EXTS),
            key=lambda p: p.name)
        self.run_dir = folder
        self.frames = []
        for i, p in enumerate(files, start=1):
            try:
                mtime = datetime.fromtimestamp(p.stat().st_mtime).strftime(
                    "%Y-%m-%d_%H-%M-%S")
            except OSError:
                mtime = ""
            self.frames.append((str(p), mtime))
            self.counter = i
        return list(self.frames)

    # ------------------------------------------------------------------
    @property
    def has_frames(self):
        return len(self.frames) > 0

    @property
    def run_dir_str(self):
        return str(self.run_dir) if self.run_dir is not None else None
