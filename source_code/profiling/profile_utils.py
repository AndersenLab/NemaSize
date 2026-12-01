"""
Shared helpers for the body-profile add-on modules
(``plot_intensity_profile.py``, ``plot_curvature_profile.py``).

Lightweight on purpose (numpy, cv2, stdlib only) so importing it never pulls
in matplotlib/scipy or the YOLO pipeline.
"""

import re
from pathlib import Path

import cv2
import numpy as np

RAW_IMAGE_EXTENSIONS = (".tif", ".tiff", ".TIF", ".TIFF", ".png", ".jpg", ".jpeg")


def resample_polyline(points: np.ndarray, n_points: int) -> np.ndarray:
    """Resample an ordered ``(M, 2)`` (x, y) polyline to ``n_points`` positions
    evenly spaced by cumulative arc length (endpoints included)."""
    diffs = np.diff(points, axis=0)
    seg_len = np.hypot(diffs[:, 0], diffs[:, 1])
    cum = np.concatenate([[0.0], np.cumsum(seg_len)])
    total = cum[-1]
    if total <= 0:
        raise ValueError("Degenerate skeleton: zero arc length.")
    targets = np.linspace(0.0, total, n_points)
    x = np.interp(targets, cum, points[:, 0])
    y = np.interp(targets, cum, points[:, 1])
    return np.stack([x, y], axis=1)


def image_stem_from_txt(txt_path: Path) -> str:
    """Strip the trailing ``_roi_<id>`` suffix from a contour/skeleton txt
    filename's stem to recover its source image's stem."""
    m = re.match(r"^(.+)_roi_\d+$", txt_path.stem)
    return m.group(1) if m else txt_path.stem


def resolve_raw_image_path(
    txt_path: Path, image_dir: Path, channel_sub: tuple[str, str] | None = None,
) -> Path:
    """Find the raw image matching a ``..._roi_<id>.txt`` file's source image stem.

    ``channel_sub`` is an optional ``(old, new)`` substring pair applied to the
    resolved stem before searching ``image_dir`` — used to derive a second
    channel's filename (e.g. a GFP image named with ``_w1`` where the
    brightfield/mask image used ``_w2``) when the two channels live in
    different folders but otherwise share a naming convention.
    """
    image_stem = image_stem_from_txt(txt_path)
    if channel_sub is not None:
        old, new = channel_sub
        image_stem = image_stem.replace(old, new)
    for ext in RAW_IMAGE_EXTENSIONS:
        candidate = image_dir / (image_stem + ext)
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"No raw image found for stem '{image_stem}' in {image_dir} "
        f"(tried extensions {RAW_IMAGE_EXTENSIONS})"
    )


def load_raw_image(image_path: Path) -> np.ndarray:
    """Load the raw image preserving its native bit depth (e.g. uint16 TIFF)."""
    img = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img
