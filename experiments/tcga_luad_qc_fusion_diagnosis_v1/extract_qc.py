#!/usr/bin/env python3
"""Extract per-neighborhood image, segmentation and spatial QC metrics.

This is a read-only pass over the existing TCGA-LUAD feature extraction. It
does not alter CellViT/CONCH features or use RNA/survival labels.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import median_abs_deviation
from skimage.color import rgb2hed
import openslide


TYPES = ["Neoplastic", "Inflammatory", "Connective", "Dead", "Epithelial"]


def image_features(rgb: np.ndarray):
    # Use the same 128 px resize and tissue mask as the earlier pilot so the
    # whole-field focus and tissue metrics are directly comparable.
    im = Image.fromarray(rgb).resize((128, 128), Image.Resampling.BILINEAR)
    a = np.asarray(im, dtype=np.uint8)
    hsv = cv2.cvtColor(a, cv2.COLOR_RGB2HSV)
    gray = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY)
    sat = (a.max(axis=2).astype(np.int16) - a.min(axis=2).astype(np.int16))
    bright = a.mean(axis=2)
    tissue = (sat > 12) | (bright < 235)
    lap = cv2.Laplacian(gray, cv2.CV_64F)

    # The center field contains the anchor cell. A 24 um central patch offers
    # a more specific focus measure than whole-field variance when the tissue
    # around a real sparse/mucinous area is otherwise mostly white.
    h, w = rgb.shape[:2]
    cx, cy = w // 2, h // 2
    halfx, halfy = max(8, int(round(12 * (w / 113.0)))), max(8, int(round(12 * (h / 113.0))))
    center = rgb[max(0, cy-halfy):min(h, cy+halfy), max(0, cx-halfx):min(w, cx+halfx)]
    center = cv2.resize(center, (64, 64), interpolation=cv2.INTER_AREA)
    center_gray = cv2.cvtColor(center, cv2.COLOR_RGB2GRAY)
    center_lap = cv2.Laplacian(center_gray, cv2.CV_64F)

    # HED optical density summaries are descriptive stain checks, not a stain
    # normalization step. Input stays RGB and no fitted cohort parameters are
    # used here.
    hed = rgb2hed(a.astype(np.float32) / 255.0)
    tissue_hed = hed[tissue]
    if tissue_hed.size == 0:
        hq = np.zeros(3, dtype=float)
    else:
        hq = np.median(tissue_hed, axis=0)
    return {
        "image_tissue_fraction": float(tissue.mean()),
        "image_focus_laplacian_var_128": float(lap.var()),
        "center_focus_laplacian_var_64": float(center_lap.var()),
        "mean_saturation_rgb_range": float(sat.mean()),
        "mean_brightness_0_255": float(bright.mean()),
        "dark_pixel_fraction_lt60": float((bright < 60).mean()),
        "very_dark_pixel_fraction_lt35": float((bright < 35).mean()),
        "bright_pixel_fraction_gt240": float((bright > 240).mean()),
        "tissue_dark_fraction_lt80": float(((bright < 80) & tissue).sum() / max(1, tissue.sum())),
        "hed_hematoxylin_median": float(hq[0]),
        "hed_eosin_median": float(hq[1]),
        "hed_dab_median": float(hq[2]),
    }


def robust_z_by_slide(df: pd.DataFrame, col: str):
    out = np.zeros(len(df), dtype=float)
    for _, ix in df.groupby("slide_id", sort=False).groups.items():
        vals = pd.to_numeric(df.loc[ix, col], errors="coerce").to_numpy(float)
        med = np.nanmedian(vals)
        mad = median_abs_deviation(vals, nan_policy="omit", scale="normal")
        if not np.isfinite(mad) or mad < 1e-9:
            mad = np.nanstd(vals)
        if not np.isfinite(mad) or mad < 1e-9:
            mad = 1.0
        out[df.index.get_indexer(ix)] = (vals - med) / mad
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-root", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    src, out = a.source_root, a.out
    out.mkdir(parents=True, exist_ok=True)
    (out / "qc_contact_sheets").mkdir(exist_ok=True)
    idx = pd.read_parquet(src / "assembled/neighborhood_index.parquet")
    c = pd.read_parquet(src / "optimized/C_optimized.parquet")
    s = pd.read_parquet(src / "optimized/S_optimized.parquet")
    v = pd.read_parquet(src / "assembled/V_keyed_metadata.parquet")
    idx = idx.loc[idx.neighborhood_radius_um.eq(100)].copy()
    c = c.loc[c.neighborhood_radius_um.eq(100)].copy()
    s = s.loc[s.neighborhood_radius_um.eq(100)].copy()
    v113 = v.loc[v.fov_um.eq(113.0), ["neighborhood_id", "crop_in_bounds", "tissue_pixel_fraction"]].copy()
    v200 = v.loc[v.fov_um.eq(200.0), ["neighborhood_id", "crop_in_bounds", "tissue_pixel_fraction"]].copy()
    v113 = v113.rename(columns={"crop_in_bounds": "crop_in_bounds_113", "tissue_pixel_fraction": "tissue_fraction_113"})
    v200 = v200.rename(columns={"crop_in_bounds": "crop_in_bounds_200", "tissue_pixel_fraction": "tissue_fraction_200"})
    ccols = ["neighborhood_id", "included", "cell_count", "tissue_area_mm2", "density_cells_per_mm2",
             "confidence_mean", "center_cell_id", *[f"{t}_count" for t in TYPES]]
    scols = ["neighborhood_id", "included", "edge_count", "edge_type_pair_entropy", "same_type_edge_fraction",
             *[f"{t}_support_cells" for t in TYPES], *[f"nn_{p}_support" for p in []]]
    # Expose all type-pair support counts. The available S table stores these
    # as nn_<pair>_support alongside permutation-based Z statistics.
    pair_support = [col for col in s.columns if col.startswith("nn_") and col.endswith("_support")]
    scols += pair_support
    d = idx.merge(c[ccols], on="neighborhood_id", how="inner", suffixes=("_index", "_C"), validate="one_to_one")
    d = d.merge(s[scols], on="neighborhood_id", how="inner", suffixes=("", "_S"), validate="one_to_one")
    d = d.merge(v113, on="neighborhood_id", how="inner", validate="one_to_one")
    d = d.merge(v200, on="neighborhood_id", how="inner", validate="one_to_one")
    # The baseline analysis cohort is the intersection of existing C/S/V and
    # index QC. Keep this mask explicit so all downstream comparisons use the
    # same 8,409 rows before the new QC filters are applied.
    base = (d.included_index.fillna(False).astype(bool)
            & d.included_C.fillna(False).astype(bool)
            & d.included.fillna(False).astype(bool)
            & d.crop_in_bounds_113.fillna(False).astype(bool)
            & d.crop_in_bounds_200.fillna(False).astype(bool)
            & d.tissue_fraction_113.ge(.30)
            & d.tissue_fraction_200.ge(.30))
    d = d.loc[base].copy().reset_index(drop=True)
    if len(d) != 8409 or d.patient_id.nunique() != 100:
        raise ValueError(f"Expected baseline cohort 8409/100, received {len(d)}/{d.patient_id.nunique()}")

    manifest = pd.read_csv(src / "assembled/pilot_manifest.csv", usecols=["slide_id", "raw_path"])
    path_by_slide = dict(zip(manifest.slide_id.astype(str), manifest.raw_path.astype(str)))
    members_dir = src / "assembled/members"
    member_paths = list(members_dir.glob("*.parquet"))
    by_slide = {}
    for p in member_paths:
        # Member parquet filenames start with the same slide_id stored in the
        # index. Match by filename to avoid loading the full cohort at once.
        for sid in d.loc[d.slide_id.astype(str).map(lambda x: p.name.startswith(x)), "slide_id"].astype(str).unique():
            by_slide[sid] = p
    # Resolve all 100 member files with a conservative patient/slide lookup.
    # Most slide IDs are long, making prefix matching unambiguous.
    missing = set(d.slide_id.astype(str)) - set(by_slide)
    if missing:
        for p in member_paths:
            stem = p.stem
            candidates = [sid for sid in missing if sid in stem]
            if len(candidates) == 1:
                by_slide[candidates[0]] = p
        missing = set(d.slide_id.astype(str)) - set(by_slide)
    if missing:
        raise ValueError(f"Could not map member parquets for {len(missing)} slides; example={list(missing)[:2]}")

    # One slide is held open at a time; images and cell members are streamed.
    image_rows, member_rows = [], []
    crop_preview = []
    for slide_id, ids in d.groupby("slide_id", sort=False).groups.items():
        slide_path = path_by_slide.get(str(slide_id))
        if not slide_path or not Path(slide_path).exists():
            raise FileNotFoundError(f"WSI missing for slide {slide_id}: {slide_path}")
        slide = openslide.OpenSlide(slide_path)
        rows = d.loc[ids]
        member = pd.read_parquet(by_slide[str(slide_id)])
        member["neighborhood_id"] = member.neighborhood_id.astype(str)
        member_groups = {k: g for k, g in member.groupby("neighborhood_id", sort=False)}
        for row in rows.itertuples(index=False):
            wid = max(32, int(round(113.0 / float(row.mpp_x))))
            hei = max(32, int(round(113.0 / float(row.mpp_y))))
            x0 = int(round(float(row.center_x_um) / float(row.mpp_x) - wid / 2))
            y0 = int(round(float(row.center_y_um) / float(row.mpp_y) - hei / 2))
            rgb = np.asarray(slide.read_region((x0, y0), 0, (wid, hei)).convert("RGB"))
            feat = image_features(rgb)
            feat.update({"neighborhood_id": str(row.neighborhood_id), "slide_id": str(slide_id)})
            image_rows.append(feat)
            cells = member_groups.get(str(row.neighborhood_id))
            if cells is None or len(cells) == 0:
                member_rows.append({"neighborhood_id": str(row.neighborhood_id), "member_count_table": 0,
                                    "member_confidence_mean": np.nan, "member_confidence_median": np.nan,
                                    "center_confidence": np.nan, "spatial_type_pair_support_n": 0})
            else:
                center = cells.loc[cells.member_cell_id.astype(str).eq(str(row.center_cell_id_index))]
                member_rows.append({"neighborhood_id": str(row.neighborhood_id), "member_count_table": int(len(cells)),
                                    "member_confidence_mean": float(cells.confidence.mean()),
                                    "member_confidence_median": float(cells.confidence.median()),
                                    "center_confidence": float(center.confidence.iloc[0]) if len(center) else np.nan,
                                    "spatial_type_pair_support_n": int((cells.groupby("cell_type").size() >= 2).sum())})
            if len(crop_preview) < 1:
                pass
        slide.close()
        if member_rows:
            # Free per-slide member frames promptly.
            del member, member_groups
        print(f"processed slide {slide_id}: {len(rows)} neighborhoods", flush=True)

    im = pd.DataFrame(image_rows)
    mem = pd.DataFrame(member_rows)
    q = d.merge(im, on=["neighborhood_id", "slide_id"], validate="one_to_one")
    q = q.merge(mem, on="neighborhood_id", validate="one_to_one")
    # Robust, within-slide focus/stain outliers account for scanner and stain
    # variation across the 100 slides.
    q["center_focus_robust_z"] = robust_z_by_slide(q, "center_focus_laplacian_var_64")
    q["image_focus_robust_z"] = robust_z_by_slide(q, "image_focus_laplacian_var_128")
    q["saturation_robust_z"] = robust_z_by_slide(q, "mean_saturation_rgb_range")
    q["hematoxylin_robust_z"] = robust_z_by_slide(q, "hed_hematoxylin_median")
    q["eosin_robust_z"] = robust_z_by_slide(q, "hed_eosin_median")
    # Direct technical indicators use the pilot's fixed image cutoffs, with
    # slide-normalized 1st-percentile focus as a scanner-aware sensitivity.
    q["flag_focus_low"] = ((q.image_focus_laplacian_var_128 < 25)
                           | (q.image_focus_robust_z <= -2.576)
                           | (q.center_focus_robust_z <= -2.576))
    q["flag_focus_borderline"] = q.center_focus_robust_z.le(-1.645)
    q["flag_tissue_sparse_in_crop"] = q.image_tissue_fraction.lt(.15)
    q["flag_stain_extreme"] = (q.mean_saturation_rgb_range.lt(8)
                                 | q.mean_saturation_rgb_range.gt(120)
                                 | q.mean_brightness_0_255.gt(245)
                                 | q.hematoxylin_robust_z.abs().gt(3.5)
                                 | q.eosin_robust_z.abs().gt(3.5))
    q["flag_fold_candidate"] = (q.tissue_dark_fraction_lt80.gt(.55)
                                & q.very_dark_pixel_fraction_lt35.gt(.15))
    q["flag_dark_fold_or_stain"] = q.flag_fold_candidate | q.flag_stain_extreme
    q["flag_cell_confidence_low"] = ((q.member_confidence_mean.lt(.60)
                                      | q.center_confidence.lt(.40))
                                     & q.member_confidence_mean.notna())
    q["flag_spatial_support_low"] = (q.edge_count.lt(30)
                                     | q.spatial_type_pair_support_n.lt(2))
    q["flag_low_cell_count_context_only"] = q.cell_count_C.lt(10)
    q["technical_flag_count_direct"] = q[["flag_focus_low", "flag_tissue_sparse_in_crop",
        "flag_stain_extreme", "flag_fold_candidate", "flag_cell_confidence_low"]].sum(axis=1)
    # Three nested QC grades. Sparse cellularity/spatial support alone does
    # not remove a neighborhood: it is retained as a low-density/low-support
    # context label unless accompanied by technical evidence.
    q["keep_qc_loose"] = q.technical_flag_count_direct.lt(2)
    q["keep_qc_moderate"] = q.technical_flag_count_direct.eq(0)
    q["keep_qc_strict"] = q.technical_flag_count_direct.eq(0) & ~(q.flag_spatial_support_low & q.flag_focus_borderline)
    q["qc_category"] = np.select(
        [q.technical_flag_count_direct.ge(2), q.technical_flag_count_direct.eq(1),
         q.flag_spatial_support_low],
        ["multiple_technical_flags", "single_technical_flag", "spatial_support_low_only"],
        default="no_flag")
    q.to_parquet(out / "neighborhood_qc_metrics_private.parquet", index=False)
    q.drop(columns=["source_slide_path"], errors="ignore").to_csv(out / "neighborhood_qc_metrics_private.csv.gz", index=False)
    (out / "qc_feature_extraction_summary.json").write_text(json.dumps({
        "n_baseline": len(q), "n_patients": int(q.patient_id.nunique()), "n_slides": int(q.slide_id.nunique()),
        "source_root": str(src), "wsi_images_read": len(im), "member_tables_read": len(member_paths),
        "image_metric_note": "113um level-0 WSI crop, prior pilot tissue/focus metric recipe plus central 24um focus and HED descriptive stain summaries",
        "qc_tier_note": "Nested, preregistered before clustering. Sparse cell count alone is never excluded. Low spatial support contributes only when paired with borderline central focus in the strict tier.",
        "caveat": "Automated flags are candidates for visual review; folds/stain and true morphology cannot be definitively separated by these metrics alone."
    }, indent=2, ensure_ascii=False))
    print("saved", len(q), "neighborhood metrics", flush=True)


if __name__ == "__main__":
    main()
