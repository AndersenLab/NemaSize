"""
Per-worm mean fluorescence intensity (background-subtracted) for NemaSize.

Add-on analysis module for NemaSize. Simpler sibling of
``plot_intensity_profile.py``: instead of a head-to-tail profile it reports a
single number per worm per fluorescence channel — the mean raw pixel
intensity inside the worm contour minus the local background — so each worm
can be classified (e.g. GFP+/-, RFP+/-) downstream alongside its length.

It consumes the ``contour_skeleton_txt/<image>_roi_<n>.txt`` files (and
``worm_sizes.csv``) already produced by the NemaSize pipeline run on the
brightfield images, plus one pixel-aligned fluorescence image per channel.
It does not call into the YOLO pipeline.

Background subtraction (identical to ``plot_intensity_profile.py``; the same
helper functions are imported from it): local background is the mean raw
intensity of an annular band that starts ``--bg-gap-px`` pixels outside the
worm contour and is ``--bg-band-px`` pixels wide, measured in the channel
being quantified. Pixels belonging to *other* worms detected in the same
image are excluded from the band (disable with ``--no-exclude-neighbors``).
Background-subtracted intensity = mean intensity inside the contour - band
mean.

Input layout
------------
Each channel is a folder whose image filenames match the brightfield image
stems exactly (``<image>.TIF`` in every folder), e.g.::

    my_project/
        raw_images/    <image>.TIF   (brightfield, run through NemaSize)
        fluor_gfp/     <image>.TIF
        fluor_rfp/     <image>.TIF
        NemaSize_output/skeleton/{worm_sizes.csv, contour_skeleton_txt/}

Usage
-----
    python profiling/quantify_overall_fluorescence.py \
        --txt-dir  my_project/NemaSize_output/skeleton/contour_skeleton_txt \
        --image-dir my_project/raw_images \
        --channel GFP=my_project/fluor_gfp \
        --channel RFP=my_project/fluor_rfp \
        --design-csv my_project/design/plate1_design.csv \
        --design-csv my_project/design/plate2_design.csv \
        --output-csv my_project/worm_fluorescence.csv \
        --qc-dir my_project/fluorescence_qc

``worm_sizes.csv`` is auto-detected two folders above ``--txt-dir`` (override
with ``--worm-sizes-csv``). ``--design-csv`` (repeatable, optional) is joined
on plate + well; both the ``Metadata_Plate`` and the misspelt
``Metatdata_Plate`` headers are accepted. ``--qc-dir`` (optional) saves one
overlay PNG per image showing worm contours and the counted background band.

Output: one row per worm (including worms in ``worm_sizes.csv`` that have no
contour file, flagged ``no_contour_txt`` with blank fluorescence), with
columns ``<CH>_mean_raw``, ``<CH>_median_raw``, ``<CH>_std_raw``,
``<CH>_bg_mean``, ``<CH>_bg_std``, ``<CH>_mean_bgsub`` and
``<CH>_median_bgsub`` per channel, in raw camera counts. ``Fluor_QC_Flags``
is ``;``-joined from: ``multi_contour`` (largest contour used),
``bg_band_empty``, ``bg_band_small`` (< 50 px after exclusions),
``no_contour_txt``, ``error:<msg>``.
"""

import argparse
import csv
import re
import sys
import warnings
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))          # profile_utils, plot_intensity_profile
sys.path.insert(0, str(_HERE.parent))   # visualize_contour_skeleton (source_code/)
from visualize_contour_skeleton import (  # noqa: E402
    group_txt_by_image,
    parse_contour_skeleton_txt,
)
from profile_utils import load_raw_image, resolve_raw_image_path  # noqa: E402
from plot_intensity_profile import (  # noqa: E402
    compute_background_band,
    compute_background_level,
    rasterize_mask,
)

MIN_BG_PIXELS = 50  # same "noisy estimate" threshold as plot_intensity_profile.py
STAT_SUFFIXES = (
    "mean_raw", "median_raw", "std_raw", "bg_mean", "bg_std",
    "mean_bgsub", "median_bgsub",
)
STEM_RE = re.compile(
    r"^(?P<date>[^-]+)-(?P<exp>[^-]+)-(?P<plate>[^-_]+)(?:-(?P<mag>[^_]+))?_(?P<well>[A-Za-z]\d+)$"
)
SIZE_COLUMNS_SKIPPED = {"Filename", "Metadata_Plate", "Metadata_Well", "Worm_ID"}
DESIGN_PLATE_KEYS = ("Metadata_Plate", "Metatdata_Plate")


# ---------------------------------------------------------------------------
# Metadata helpers
# ---------------------------------------------------------------------------

def parse_plate_well(image_stem: str) -> tuple[str, str]:
    m = STEM_RE.match(image_stem)
    return (m.group("plate"), m.group("well")) if m else ("NA", "NA")


def read_worm_sizes(path: Path | None) -> tuple[dict[str, dict], list[str]]:
    """``{roi_stem: row}`` from worm_sizes.csv plus its extra column names."""
    if path is None or not path.exists():
        return {}, []
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        rows = {Path(r["Filename"]).stem: r for r in reader}
        extra = [c for c in (reader.fieldnames or []) if c not in SIZE_COLUMNS_SKIPPED]
    return rows, extra


def read_design(paths: list[Path]) -> tuple[dict[tuple[str, str], dict], list[str]]:
    """``{(plate, well): row}`` merged across design files + extra column names."""
    design: dict[tuple[str, str], dict] = {}
    columns: list[str] = []
    for path in paths:
        with open(path, newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            plate_key = next((k for k in DESIGN_PLATE_KEYS if k in (reader.fieldnames or [])), None)
            if plate_key is None or "Metadata_Well" not in (reader.fieldnames or []):
                raise ValueError(f"{path}: needs Metadata_Plate (or Metatdata_Plate) and Metadata_Well columns")
            for c in reader.fieldnames:
                if c not in (plate_key, "Metadata_Well") and c not in columns:
                    columns.append(c)
            for r in reader:
                design[(r[plate_key], r["Metadata_Well"])] = r
    return design, columns


# ---------------------------------------------------------------------------
# Quantification
# ---------------------------------------------------------------------------

def contours_px_from_txt(txt_path: Path, w: int, h: int) -> list[np.ndarray]:
    contours_norm, _ = parse_contour_skeleton_txt(txt_path)
    return [c * np.array([w, h]) for c in contours_norm]


def quantify_worm(
    contours_px: list[np.ndarray],
    neighbor_contours_px: list[np.ndarray],
    channel_imgs: dict[str, np.ndarray],
    bg_gap_px: int,
    bg_band_px: int,
) -> tuple[dict, np.ndarray, tuple[int, int], np.ndarray, list[str]]:
    """Measure one worm. Returns ``(values, band_crop, (x0, y0), mask_crop, flags)``."""
    flags: list[str] = []
    if len(contours_px) > 1:
        flags.append("multi_contour")
        contours_px = [max(
            contours_px,
            key=lambda c: cv2.contourArea(c.astype(np.float32).reshape(-1, 1, 2)),
        )]
    h, w = next(iter(channel_imgs.values())).shape[:2]

    pad = bg_gap_px + bg_band_px + 2
    pts = contours_px[0]
    x0 = max(0, int(np.floor(pts[:, 0].min())) - pad)
    y0 = max(0, int(np.floor(pts[:, 1].min())) - pad)
    x1 = min(w, int(np.ceil(pts[:, 0].max())) + pad)
    y1 = min(h, int(np.ceil(pts[:, 1].max())) + pad)
    offset = np.array([x0, y0])
    shape = (y1 - y0, x1 - x0)

    mask = rasterize_mask([c - offset for c in contours_px], shape)
    band = compute_background_band(mask, bg_gap_px, bg_band_px)
    n_excluded = 0
    if neighbor_contours_px:
        neighbor_mask = rasterize_mask([c - offset for c in neighbor_contours_px], shape)
        n_excluded = int((band & neighbor_mask).sum())
        band = band & ~neighbor_mask

    values: dict = {"Mask_Area_px": int(mask.sum()), "BG_Band_px": int(band.sum()),
                    "BG_Neighbor_px_excluded": n_excluded}
    if values["BG_Band_px"] == 0:
        flags.append("bg_band_empty")
    elif values["BG_Band_px"] < MIN_BG_PIXELS:
        flags.append("bg_band_small")

    for name, img in channel_imgs.items():
        crop = img[y0:y1, x0:x1]
        vals = crop[mask].astype(np.float64)
        bg_mean, bg_std, _ = compute_background_level(crop, band)
        mean_raw, median_raw = float(vals.mean()), float(np.median(vals))
        values.update({
            f"{name}_mean_raw": mean_raw,
            f"{name}_median_raw": median_raw,
            f"{name}_std_raw": float(vals.std()),
            f"{name}_bg_mean": bg_mean,
            f"{name}_bg_std": bg_std,
            f"{name}_mean_bgsub": mean_raw - bg_mean,
            f"{name}_median_bgsub": median_raw - bg_mean,
        })
    return values, band, (x0, y0), mask, flags


# ---------------------------------------------------------------------------
# QC overlay
# ---------------------------------------------------------------------------

def _stretch_bgr(img: np.ndarray, lo_pct: float, hi_pct: float) -> np.ndarray:
    lo, hi = np.percentile(img[::4, ::4], [lo_pct, hi_pct])
    disp = np.clip((img.astype(np.float32) - lo) / max(hi - lo, 1.0), 0, 1)
    return cv2.cvtColor((disp * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


def save_qc_overlay(
    out_path: Path, bf: np.ndarray, channel_imgs: dict[str, np.ndarray],
    contours: dict[int, list[np.ndarray]], band_union: np.ndarray, scale: float = 0.5,
) -> None:
    panels = []
    for label, img, pcts in [("BF", bf, (0.5, 99.5))] + [(n, i, (1.0, 99.9)) for n, i in channel_imgs.items()]:
        disp = _stretch_bgr(img, *pcts)
        if label != "BF":
            region = disp[band_union].astype(np.float32)
            disp[band_union] = (region * 0.6 + np.array([255, 0, 255], np.float32) * 0.4).astype(np.uint8)
        for worm_id, cs in contours.items():
            polys = [c.astype(np.int32).reshape(-1, 1, 2) for c in cs]
            cv2.polylines(disp, polys, True, (0, 255, 0), 2)
            x, y = polys[0].reshape(-1, 2).min(axis=0)
            cv2.putText(disp, str(worm_id), (int(x), max(int(y) - 4, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(disp, label, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (255, 255, 255), 3, cv2.LINE_AA)
        panels.append(cv2.resize(disp, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), np.hstack(panels))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_channel_arg(spec: str) -> tuple[str, Path]:
    name, sep, folder = spec.partition("=")
    if not sep or not name or not folder:
        raise argparse.ArgumentTypeError(f"--channel expects NAME=DIR, got '{spec}'")
    return name, Path(folder)


def main() -> None:
    p = argparse.ArgumentParser(
        description="Per-worm background-subtracted mean fluorescence intensity.")
    p.add_argument("--txt-dir", type=Path, required=True,
                   help="Folder of contour_skeleton_txt/*.txt from the NemaSize pipeline.")
    p.add_argument("--image-dir", type=Path, required=True,
                   help="Brightfield image folder the pipeline ran on (used for image size / QC).")
    p.add_argument("--channel", type=parse_channel_arg, action="append", required=True,
                   metavar="NAME=DIR",
                   help="Fluorescence channel: name and folder of images whose stems match "
                        "the brightfield stems. Repeat for several channels.")
    p.add_argument("--worm-sizes-csv", type=Path, default=None,
                   help="worm_sizes.csv (default: <txt-dir>/../worm_sizes.csv if present).")
    p.add_argument("--design-csv", type=Path, action="append", default=[],
                   help="Plate design CSV joined on plate + well. Repeatable.")
    p.add_argument("--output-csv", type=Path, default=None,
                   help="Output CSV (default: <txt-dir>/../worm_fluorescence.csv).")
    p.add_argument("--bg-gap-px", type=int, default=5,
                   help="Gap (px) between the worm contour and the background band (default 5).")
    p.add_argument("--bg-band-px", type=int, default=15,
                   help="Width (px) of the background band (default 15).")
    p.add_argument("--no-exclude-neighbors", action="store_true",
                   help="Do not exclude other detected worms from the background band.")
    p.add_argument("--qc-dir", type=Path, default=None,
                   help="Save one overlay PNG per image (contours + counted background band).")
    args = p.parse_args()

    channels = dict(args.channel)
    if len(channels) != len(args.channel):
        p.error("duplicate --channel names")
    output_csv = args.output_csv or args.txt_dir.parent / "worm_fluorescence.csv"
    sizes_path = args.worm_sizes_csv or args.txt_dir.parent / "worm_sizes.csv"

    sizes, size_cols = read_worm_sizes(sizes_path)
    if not sizes:
        warnings.warn(f"No worm sizes read from {sizes_path}; Length_um etc. will be absent.")
    design, design_cols = read_design(args.design_csv)

    groups = group_txt_by_image(args.txt_dir)
    if not groups:
        p.error(f"No .txt files in {args.txt_dir}")

    fluor_cols = [f"{n}_{s}" for n in channels for s in STAT_SUFFIXES]
    columns = (["Worm_ROI", "Image_Stem", "Metadata_Plate", "Metadata_Well", "Worm_ID"]
               + design_cols + size_cols
               + ["Mask_Area_px", "BG_Band_px", "BG_Neighbor_px_excluded"]
               + fluor_cols + ["Fluor_QC_Flags"])

    rows: list[dict] = []
    done_rois: set[str] = set()
    for image_stem, txt_paths in tqdm(groups.items(), desc="Quantifying fluorescence"):
        bf_path = resolve_raw_image_path(txt_paths[0], args.image_dir)
        bf = load_raw_image(bf_path)
        h, w = bf.shape[:2]
        channel_imgs = {}
        for name, folder in channels.items():
            img = load_raw_image(resolve_raw_image_path(txt_paths[0], folder))
            if img.shape[:2] != (h, w):
                raise ValueError(f"{name} image for {image_stem} is {img.shape[1]}x{img.shape[0]}, "
                                 f"expected {w}x{h} like the brightfield image.")
            channel_imgs[name] = img

        parsed: dict[Path, list[np.ndarray]] = {}
        for tp in txt_paths:
            try:
                parsed[tp] = contours_px_from_txt(tp, w, h)
            except Exception as exc:
                parsed[tp] = []
                warnings.warn(f"[{tp.name}] could not parse contour file: {exc}", RuntimeWarning)

        plate, well = parse_plate_well(image_stem)
        band_union = np.zeros((h, w), dtype=bool)
        qc_contours: dict[int, list[np.ndarray]] = {}
        for tp in txt_paths:
            roi = tp.stem
            worm_id = int(roi.rsplit("_roi_", 1)[1]) if "_roi_" in roi else -1
            row = {"Worm_ROI": roi, "Image_Stem": image_stem, "Metadata_Plate": plate,
                   "Metadata_Well": well, "Worm_ID": worm_id}
            row.update({c: design.get((plate, well), {}).get(c, "") for c in design_cols})
            row.update({c: sizes.get(roi, {}).get(c, "") for c in size_cols})
            try:
                if not parsed[tp]:
                    raise ValueError("no contour")
                neighbors = [] if args.no_exclude_neighbors else [
                    c for other, cs in parsed.items() if other != tp for c in cs]
                values, band, (x0, y0), _, flags = quantify_worm(
                    parsed[tp], neighbors, channel_imgs, args.bg_gap_px, args.bg_band_px)
                row.update(values)
                bh, bw = band.shape
                band_union[y0:y0 + bh, x0:x0 + bw] |= band
                qc_contours[worm_id] = parsed[tp]
                row["Fluor_QC_Flags"] = ";".join(flags)
            except Exception as exc:
                row["Fluor_QC_Flags"] = f"error:{exc}"
                warnings.warn(f"[{tp.name}] skipped: {exc}", RuntimeWarning)
            rows.append(row)
            done_rois.add(roi)

        if args.qc_dir is not None:
            save_qc_overlay(args.qc_dir / f"{image_stem}_qc.png", bf, channel_imgs,
                            qc_contours, band_union)

    for roi, size_row in sizes.items():
        if roi in done_rois:
            continue
        image_stem = roi.rsplit("_roi_", 1)[0]
        plate, well = parse_plate_well(image_stem)
        row = {"Worm_ROI": roi, "Image_Stem": image_stem, "Metadata_Plate": plate,
               "Metadata_Well": well, "Worm_ID": size_row.get("Worm_ID", "")}
        row.update({c: design.get((plate, well), {}).get(c, "") for c in design_cols})
        row.update({c: size_row.get(c, "") for c in size_cols})
        row["Fluor_QC_Flags"] = "no_contour_txt"
        rows.append(row)

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(output_csv, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore", restval="")
        writer.writeheader()
        for r in rows:
            writer.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    n_flagged = sum(1 for r in rows if r.get("Fluor_QC_Flags"))
    print(f"Wrote {len(rows)} worms ({n_flagged} with QC flags) -> {output_csv}")


if __name__ == "__main__":
    main()
