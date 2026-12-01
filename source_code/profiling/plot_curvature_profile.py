"""
Plot the curvature profile along the worm body axis.

Add-on analysis module for NemaSize, companion to ``plot_intensity_profile.py``.
Reads the contour/skeleton ``.txt`` file already produced by
``skeletonize_worms.py`` (``save_contour_skeleton_txt=True``), smooths the
skeleton polyline, and plots signed curvature as a function of body
coordinate (0 = one end of the skeleton, 1 = the other end).

Only the skeleton is used; the raw image is needed solely for its pixel
dimensions (the txt coordinates are normalised by the original image width
and height, which differ if the image is not square) and for the overlay
background.

Method
------
1. Denormalise the skeleton to full-image pixel coordinates.
2. Resample it to uniform ~1 px arc-length spacing.
3. Estimate x'(s), y'(s), x''(s), y''(s) with Gaussian-derivative filters
   (``sigma = --smooth-frac`` x body length), which smooths pixel-level
   noise and differentiates in one step. The ends are first extended by
   quadratic extrapolation to limit edge bias.
4. kappa = (x' y'' - y' x'') / (x'^2 + y'^2)^(3/2), then interpolate onto
   ``--n-segments`` evenly spaced body coordinates.

Units and sign
--------------
* Curvature is in 1/px by default, or 1/um with ``--um-per-px``. The CSV also
  contains the dimensionless ``curvature_x_length`` (kappa x body length),
  which is comparable across worms of different size.
* Sign: positive = the body turns clockwise as viewed in the image, going from
  body coordinate 0 to 1. The head/tail identity of the two skeleton ends is
  arbitrary, so reversing the direction flips the sign (``--flip`` does this).
* The first/last ``--trim-frac`` of the body are flagged in the CSV
  (``in_trimmed_end``) and excluded from the reported mean |kappa|, since
  Gaussian smoothing is least reliable at the ends. They are still plotted.

Usage
-----
    python profiling/plot_curvature_profile.py \
        --txt-path   path/to/contour_skeleton_txt/IMG_roi_0.txt \
        --image-dir  path/to/raw_images \
        --output-dir path/to/curvature_profile

Batch mode: use ``--txt-dir`` instead of ``--txt-path``. Worms that fail are
skipped with a warning. ``--image-path`` can point directly at one raw image
in ``--txt-path`` mode. If no raw image is available, give ``--image-size
WIDTH HEIGHT`` instead (the overlay then has no image background).

Outputs per worm: ``<stem>_curvature_profile.png`` and
``<stem>_curvature_profile.csv``.
"""

import argparse
import csv
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter1d
from tqdm import tqdm

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))          # profile_utils
sys.path.insert(0, str(_HERE.parent))   # visualize_contour_skeleton (source_code/)
from visualize_contour_skeleton import parse_contour_skeleton_txt  # noqa: E402
from profile_utils import (  # noqa: E402
    load_raw_image,
    resample_polyline,
    resolve_raw_image_path,
)


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------

def compute_curvature(
    skeleton_px: np.ndarray, n_segments: int = 100, smooth_frac: float = 0.02,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Signed curvature (1/px) of an ordered ``(M, 2)`` (x, y) pixel-space
    skeleton, sampled at ``n_segments`` evenly spaced body coordinates.

    Returns ``(curvature, points_xy, length_px)`` where ``points_xy`` is the
    ``(n_segments, 2)`` *unsmoothed* skeleton position at each body
    coordinate and ``length_px`` the skeleton arc length.
    """
    seg = np.hypot(*np.diff(skeleton_px, axis=0).T)
    keep = np.concatenate([[True], seg > 1e-9])
    pts = skeleton_px[keep]
    if len(pts) < 4:
        raise ValueError("Skeleton has too few distinct points for curvature.")

    length_px = float(np.hypot(*np.diff(pts, axis=0).T).sum())
    n_dense = max(int(np.ceil(length_px)) + 1, 8)
    dense = resample_polyline(pts, n_dense)
    ds = length_px / (n_dense - 1)
    sigma = max(smooth_frac * length_px / ds, 1.0)   # in samples

    def _extend(v: np.ndarray, pad: int, win: int) -> np.ndarray:
        """Extend both ends by ``pad`` samples using a quadratic fit to the
        outermost ``win`` samples; plain edge padding would bias curvature
        toward zero near the ends."""
        t = np.arange(len(v), dtype=float)
        lo = np.polyval(np.polyfit(t[:win], v[:win], 2), np.arange(-pad, 0))
        hi = np.polyval(np.polyfit(t[-win:], v[-win:], 2), np.arange(len(v), len(v) + pad))
        return np.concatenate([lo, v, hi])

    pad = int(np.ceil(4 * sigma))
    win = min(max(int(np.ceil(3 * sigma)), 5), n_dense)

    def _d(v: np.ndarray, order: int) -> np.ndarray:
        # Centre first: a truncated derivative kernel does not sum exactly to
        # zero, so large absolute pixel coordinates would leak into the result.
        out = gaussian_filter1d(_extend(v - v.mean(), pad, win), sigma, order=order,
                                mode="nearest", truncate=6.0)
        return out[pad:pad + len(v)] / ds ** order

    x, y = dense[:, 0], dense[:, 1]
    x1, y1, x2, y2 = _d(x, 1), _d(y, 1), _d(x, 2), _d(y, 2)
    denom = (x1 ** 2 + y1 ** 2) ** 1.5
    kappa_dense = np.divide(x1 * y2 - y1 * x2, denom, out=np.full_like(x, np.nan), where=denom > 0)

    s_dense = np.linspace(0.0, 1.0, n_dense)
    s_out = np.linspace(0.0, 1.0, n_segments)
    return (
        np.interp(s_out, s_dense, kappa_dense),
        resample_polyline(pts, n_segments),
        length_px,
    )


# ---------------------------------------------------------------------------
# Plotting / output
# ---------------------------------------------------------------------------

def plot_curvature_profile(
    body_coord: np.ndarray,
    curvature: np.ndarray,
    points_xy: np.ndarray,
    out_path: Path,
    title: str,
    unit_label: str,
    image: np.ndarray | None = None,
    pad_px: int = 20,
) -> None:
    """Left: skeleton coloured by signed curvature (over the raw image when
    given). Right: signed curvature and |curvature| versus body coordinate."""
    vmax = float(np.nanmax(np.abs(curvature))) or 1.0
    fig, (ax_img, ax) = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw={"width_ratios": [1, 1.4]})

    x0 = points_xy[:, 0].min() - pad_px
    x1 = points_xy[:, 0].max() + pad_px
    y0 = points_xy[:, 1].min() - pad_px
    y1 = points_xy[:, 1].max() + pad_px
    if image is not None:
        h, w = image.shape[:2]
        x0, x1 = max(x0, 0), min(x1, w)
        y0, y1 = max(y0, 0), min(y1, h)
        crop = image[int(y0):int(np.ceil(y1)), int(x0):int(np.ceil(x1))]
        ax_img.imshow(crop, cmap="gray", extent=(int(x0), int(x0) + crop.shape[1],
                                                  int(y0) + crop.shape[0], int(y0)))
    sc = ax_img.scatter(points_xy[:, 0], points_xy[:, 1], c=curvature, cmap="coolwarm",
                        vmin=-vmax, vmax=vmax, s=10)
    ax_img.plot(*points_xy[0], "o", mfc="none", mec="k", ms=8)
    ax_img.plot(*points_xy[-1], "o", color="k", ms=4)
    ax_img.set_xlim(x0, x1)
    ax_img.set_ylim(y1, y0)
    ax_img.set_aspect("equal")
    ax_img.set_title("Skeleton (ring = coord 0, dot = coord 1)", fontsize=9)
    fig.colorbar(sc, ax=ax_img, fraction=0.046, pad=0.04, label=f"Curvature ({unit_label})")

    ax.plot(body_coord, curvature, color="tab:blue", lw=1.5, label="Signed")
    ax.plot(body_coord, np.abs(curvature), color="tab:orange", lw=1.0, ls="--", label="Absolute")
    ax.axhline(0.0, color="gray", lw=0.8)
    ax.set_xlim(0.0, 1.0)
    ax.set_xlabel("Body coordinate (0 = skeleton start, 1 = skeleton end)")
    ax.set_ylabel(f"Curvature ({unit_label}), clockwise +")
    ax.set_title(title, fontsize=9)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def save_curvature_csv(
    out_path: Path, body_coord: np.ndarray, points_xy: np.ndarray,
    curvature: np.ndarray, length_px: float, scale: float, trim_frac: float,
) -> None:
    """``scale`` converts px lengths to output length units (1.0 or um/px);
    curvature is already in 1/(output unit)."""
    length = length_px * scale
    with open(out_path, "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["body_coord", "x_px", "y_px", "curvature", "abs_curvature",
                     "curvature_x_length", "in_trimmed_end"])
        for s, (px, py), k in zip(body_coord, points_xy, curvature):
            trimmed = int(s < trim_frac or s > 1.0 - trim_frac)
            wr.writerow([f"{s:.6f}", f"{px:.3f}", f"{py:.3f}", f"{k:.6g}",
                         f"{abs(k):.6g}", f"{k * length:.6g}", trimmed])


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def compute_and_plot_curvature_profile(
    txt_path: Path,
    output_dir: Path,
    image_path: Path | None = None,
    image_size: tuple[int, int] | None = None,
    n_segments: int = 100,
    smooth_frac: float = 0.02,
    trim_frac: float = 0.05,
    um_per_px: float | None = None,
    flip: bool = False,
) -> dict:
    """Compute and save the curvature profile for one worm.

    Either ``image_path`` (read for its dimensions and used as the overlay
    background) or ``image_size`` ``(width, height)`` must be given.

    Returns a dict with ``body_coord``, ``curvature`` (1/px or 1/um),
    ``length`` (px or um), ``mean_abs_curvature`` (excluding trimmed ends),
    ``plot_path`` and ``csv_path``.
    """
    contours_norm, skeleton_norm = parse_contour_skeleton_txt(txt_path)
    if skeleton_norm is None or len(skeleton_norm) < 2:
        raise ValueError(f"No usable skeleton found in {txt_path}")

    image = None
    if image_path is not None:
        image = load_raw_image(image_path)
        h, w = image.shape[:2]
    elif image_size is not None:
        w, h = image_size
    else:
        raise ValueError("Either image_path or image_size is required.")

    skeleton_px = skeleton_norm * np.array([w, h])
    if flip:
        skeleton_px = skeleton_px[::-1]

    curvature, points_xy, length_px = compute_curvature(skeleton_px, n_segments, smooth_frac)
    scale = um_per_px if um_per_px else 1.0
    unit_label = "1/\u00b5m" if um_per_px else "1/px"
    curvature = curvature / scale
    body_coord = np.linspace(0.0, 1.0, n_segments)
    core = (body_coord >= trim_frac) & (body_coord <= 1.0 - trim_frac)
    mean_abs = float(np.nanmean(np.abs(curvature[core]))) if core.any() else float("nan")

    output_dir.mkdir(parents=True, exist_ok=True)
    stem = txt_path.stem
    plot_path = output_dir / f"{stem}_curvature_profile.png"
    csv_path = output_dir / f"{stem}_curvature_profile.csv"

    length_unit = "\u00b5m" if um_per_px else "px"
    length_str = f"{length_px * scale:.1f} {length_unit}"
    title = f"Curvature profile \u2014 {stem}\n(length {length_str}, mean |\u03ba| = {mean_abs:.3g} {unit_label})"
    plot_curvature_profile(body_coord, curvature, points_xy, plot_path, title,
                           unit_label, image=image)
    save_curvature_csv(csv_path, body_coord, points_xy, curvature, length_px, scale, trim_frac)

    return {
        "body_coord": body_coord,
        "curvature": curvature,
        "length": length_px * scale,
        "mean_abs_curvature": mean_abs,
        "plot_path": plot_path,
        "csv_path": csv_path,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot curvature along the worm body skeleton, from existing "
                    "contour_skeleton_txt file(s)."
    )
    txt_group = parser.add_mutually_exclusive_group(required=True)
    txt_group.add_argument("--txt-path", type=str, default=None,
                           help="Path to a single *_roi_<id>.txt contour/skeleton file.")
    txt_group.add_argument("--txt-dir", type=str, default=None,
                           help="Directory of *.txt contour/skeleton files (batch).")
    parser.add_argument("--image-path", type=str, default=None,
                        help="Raw image for this worm (--txt-path mode only).")
    parser.add_argument("--image-dir", type=str, default=None,
                        help="Directory of raw images, auto-resolved per txt file "
                             "from its image stem.")
    parser.add_argument("--image-size", type=int, nargs=2, metavar=("WIDTH", "HEIGHT"),
                        default=None,
                        help="Original image width and height in px, used instead "
                             "of reading a raw image (no overlay background).")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Output directory. Default: <txt parent>/curvature_profile")
    parser.add_argument("--n-segments", type=int, default=100,
                        help="Number of body-coordinate samples (default 100).")
    parser.add_argument("--smooth-frac", type=float, default=0.02,
                        help="Gaussian smoothing sigma as a fraction of body length "
                             "(default 0.02). The skeleton is already spline-"
                             "smoothed by skeletonize_worms.py, so this is only a "
                             "light regulariser for the second derivative; larger "
                             "values flatten tight bends.")
    parser.add_argument("--trim-frac", type=float, default=0.05,
                        help="Fraction of body at each end flagged as unreliable "
                             "in the CSV and excluded from mean |curvature| "
                             "(default 0.05).")
    parser.add_argument("--um-per-px", type=float, default=None,
                        help="Pixel size in micrometres; if given, curvature is "
                             "reported in 1/um instead of 1/px.")
    parser.add_argument("--flip", action="store_true",
                        help="Reverse the skeleton direction (swaps body "
                             "coordinate 0/1 and flips the curvature sign).")
    args = parser.parse_args()

    if not (args.image_path or args.image_dir or args.image_size):
        parser.error("One of --image-path, --image-dir or --image-size is required.")
    if args.image_path and args.txt_dir:
        parser.error("--image-path only applies to --txt-path mode; use --image-dir.")
    if args.um_per_px is not None and args.um_per_px <= 0:
        parser.error("--um-per-px must be positive.")

    if args.txt_path:
        txt_paths = [Path(args.txt_path)]
    else:
        txt_paths = sorted(Path(args.txt_dir).glob("*.txt"))
        if not txt_paths:
            parser.error(f"No .txt files found in {args.txt_dir}")

    n_ok, n_failed = 0, 0
    iterator = tqdm(txt_paths, desc="Curvature profiling") if len(txt_paths) > 1 else txt_paths
    for txt_path in iterator:
        try:
            image_path = None
            if args.image_path:
                image_path = Path(args.image_path)
            elif args.image_dir:
                image_path = resolve_raw_image_path(txt_path, Path(args.image_dir))
            output_dir = (Path(args.output_dir) if args.output_dir
                          else txt_path.parent / "curvature_profile")
            result = compute_and_plot_curvature_profile(
                txt_path, output_dir, image_path=image_path,
                image_size=tuple(args.image_size) if args.image_size else None,
                n_segments=args.n_segments, smooth_frac=args.smooth_frac,
                trim_frac=args.trim_frac, um_per_px=args.um_per_px, flip=args.flip,
            )
            n_ok += 1
            if len(txt_paths) == 1:
                print(f"Curvature plot -> {result['plot_path']}")
                print(f"Curvature CSV  -> {result['csv_path']}")
                print(f"Mean |curvature| (ends trimmed) = {result['mean_abs_curvature']:.4g}")
        except Exception as exc:
            n_failed += 1
            warnings.warn(f"[{txt_path.name}] Skipped: {exc}", RuntimeWarning, stacklevel=2)

    if len(txt_paths) > 1:
        print(f"Done: {n_ok} succeeded, {n_failed} failed (of {len(txt_paths)} total).")


if __name__ == "__main__":
    main()
