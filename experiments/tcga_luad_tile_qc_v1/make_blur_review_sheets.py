#!/usr/bin/env python3
"""Render every low-focus review tile at screening and high resolution.

The output contains raw patient WSI crops and must remain private/ignored.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import openslide
import pandas as pd
from PIL import Image, ImageDraw


def crop_um(slide, x_um: float, y_um: float, size_um: float, target_mpp: float,
            mpp_x: float, mpp_y: float) -> Image.Image:
    downs = np.asarray(slide.level_downsamples, dtype=float)
    level = int(np.argmin(np.abs(mpp_x * downs - target_mpp)))
    actual_x, actual_y = mpp_x * downs[level], mpp_y * downs[level]
    sw = max(8, int(round(size_um / actual_x)))
    sh = max(8, int(round(size_um / actual_y)))
    x_um = min(max(0.0, x_um), slide.dimensions[0] * mpp_x - sw * actual_x)
    y_um = min(max(0.0, y_um), slide.dimensions[1] * mpp_y - sh * actual_y)
    x0, y0 = int(round(x_um / mpp_x)), int(round(y_um / mpp_y))
    rw = min(sw, max(1, int(math.ceil((slide.dimensions[0] - x0) / downs[level]))))
    rh = min(sh, max(1, int(math.ceil((slide.dimensions[1] - y0) / downs[level]))))
    return slide.read_region((x0, y0), level, (rw, rh)).convert("RGB").resize(
        (300, 300), Image.Resampling.LANCZOS)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-root", type=Path, required=True)
    ap.add_argument("--in-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--per-page", type=int, default=12)
    args = ap.parse_args()

    priv = args.in_root / "private"
    d = pd.read_parquet(priv / "tile_metrics_full_private.parquet")
    mask = (d.qc_assessable & d.focus_laplacian_var.lt(100) & d.focus_robust_z.le(-2.5))
    rows = d.loc[mask].sort_values(["slide_id", "focus_laplacian_var"]).reset_index(drop=True)
    manifest = pd.read_csv(args.source_root / "assembled/pilot_manifest.csv").set_index("slide_id")
    summaries = pd.read_csv(priv / "wsi_tile_summary_full_private.csv").set_index("slide_id")
    args.out.mkdir(parents=True, exist_ok=True)

    slides: dict[str, openslide.OpenSlide] = {}
    cards = []
    for n, row in enumerate(rows.itertuples(index=False), 1):
        sid = str(row.slide_id)
        slide = slides.get(sid)
        if slide is None:
            slide = openslide.OpenSlide(str(manifest.loc[sid].raw_path))
            slides[sid] = slide
        meta = summaries.loc[sid]
        mpp_x, mpp_y = float(meta.mpp_x), float(meta.mpp_y)
        x_um, y_um = float(row.x0_um), float(row.y0_um)
        screen = crop_um(slide, x_um, y_um, 256.0, 2.0, mpp_x, mpp_y)
        fine = crop_um(slide, x_um, y_um, 256.0, 0.5, mpp_x, mpp_y)
        marked = fine.copy()
        ImageDraw.Draw(marked).rectangle((2, 2, 297, 297), outline=(205, 35, 35), width=5)
        cards.append((n, screen, marked, row))
    for slide in slides.values():
        slide.close()

    card_h, page_w = 380, 640
    for page, start in enumerate(range(0, len(cards), args.per_page), 1):
        batch = cards[start:start + args.per_page]
        sheet = Image.new("RGB", (page_w, card_h * len(batch)), "white")
        draw = ImageDraw.Draw(sheet)
        for i, (n, screen, fine, row) in enumerate(batch):
            x, y = 5, i * card_h + 28
            sheet.paste(screen, (x, y))
            sheet.paste(fine, (x + 315, y))
            draw.text((x, y - 20), f"Candidate {n}/{len(cards)} | 2 μm/px", fill="black")
            draw.text((x + 315, y - 20), "0.5 μm/px", fill=(180, 25, 25))
            draw.text((x, y + 305),
                      f"focus={row.focus_laplacian_var:.1f}; z={row.focus_robust_z:.2f}; "
                      f"conf={row.confident_tissue_fraction:.2f}; "
                      f"fine conf n={int(row.fine_assessable_subtiles) if pd.notna(row.fine_assessable_subtiles) else 0}; "
                      f"fine low={row.fine_low_focus_fraction:.2f}", fill=(30, 30, 30))
        sheet.save(args.out / f"low_focus_highres_{page:02d}.jpg", quality=94)
    print({"candidate_tiles": len(cards), "pages": math.ceil(len(cards) / args.per_page) if cards else 0})


if __name__ == "__main__":
    main()
