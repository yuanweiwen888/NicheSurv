#!/usr/bin/env python3
"""Reproduce the small pilot check separating scanner gray from H&E tissue."""
from __future__ import annotations
import argparse
from pathlib import Path
import cv2
import numpy as np
import openslide
import pandas as pd


def tile_stats(slide_path: str, x_um: float, y_um: float):
    slide = openslide.OpenSlide(slide_path)
    mppx = float(slide.properties[openslide.PROPERTY_NAME_MPP_X])
    mppy = float(slide.properties[openslide.PROPERTY_NAME_MPP_Y])
    downs = np.asarray(slide.level_downsamples, float)
    level = int(np.argmin(np.abs(mppx * downs - 2.0)))
    x0, y0 = int(round(x_um / mppx)), int(round(y_um / mppy))
    rgb = np.asarray(slide.read_region((x0, y0), level, (128, 128)).convert("RGB"))
    slide.close()
    sat = rgb.max(2).astype(int) - rgb.min(2).astype(int)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    local_mean = cv2.blur(gray, (5, 5))
    texture = np.sqrt(np.maximum(cv2.blur(gray * gray, (5, 5)) - local_mean**2, 0.0))
    return [np.median(sat), np.quantile(sat, .9),
            *(float((sat > q).mean()) for q in (4, 8, 12, 16, 20)),
            np.median(texture), np.quantile(texture, .9),
            *(float((texture > q).mean()) for q in (3, 5, 8))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-root", type=Path, required=True)
    ap.add_argument("--pilot-pass3", type=Path, required=True,
                    help="previous pilot private directory with tile_metrics_pilot_private.parquet")
    a = ap.parse_args()
    tiles = pd.read_parquet(a.pilot_pass3 / "tile_metrics_pilot_private.parquet")
    manifest = pd.read_csv(a.source_root / "assembled/pilot_manifest.csv").set_index("slide_id")
    candidate = tiles[(tiles.focus_laplacian_var < 50) &
                      (tiles.fine_low_focus_fraction >= .75) &
                      (tiles.fine_assessable_subtiles >= 3)].head(5)
    control = tiles[tiles.state.eq("eligible")].sample(n=5, random_state=19)
    names = ["sat_median", "sat_p90", "sat_gt4", "sat_gt8", "sat_gt12", "sat_gt16", "sat_gt20",
             "local_sd_median", "local_sd_p90", "local_sd_gt3", "local_sd_gt5", "local_sd_gt8"]
    for label, rows in (("low-focus candidates", candidate), ("typical H&E controls", control)):
        values = []
        for row in rows.itertuples(index=False):
            meta = manifest.loc[str(row.slide_id)]
            values.append(tile_stats(str(meta.raw_path), float(row.x0_um), float(row.y0_um)))
        print(label, "n=", len(values), dict(zip(names, np.round(np.median(values, axis=0), 3))))


if __name__ == "__main__":
    main()
