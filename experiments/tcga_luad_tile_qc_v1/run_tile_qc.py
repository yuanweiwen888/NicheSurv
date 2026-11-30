#!/usr/bin/env python3
"""Read-only 256-um physical tile QC for raw TCGA-LUAD WSI."""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import traceback
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import openslide
import pandas as pd
from PIL import Image, ImageDraw

SEED = 20261130
TILE_UM = 256.0
SCREEN_MPP = 2.0
FINE_TILE_UM = 128.0
FINE_MPP = 0.5
THUMB_MAX = 2400


def mask_tissue(rgb: np.ndarray):
    a = np.asarray(rgb, dtype=np.uint8)
    mean = a.mean(axis=2)
    sat = a.max(axis=2).astype(np.int16) - a.min(axis=2).astype(np.int16)
    # Scanner glass can be gray and very dim, so darkness by itself is not
    # evidence of tissue. A 5x5 local luminance standard deviation preserves
    # faint but textured tissue while rejecting nearly uniform scanner gray.
    gray = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY).astype(np.float32)
    local_mean = cv2.blur(gray, (5, 5))
    local_var = np.maximum(cv2.blur(gray * gray, (5, 5)) - local_mean * local_mean, 0.0)
    texture = np.sqrt(local_var)
    valid = mean > 8  # OpenSlide out-of-bounds padding is black.
    # Uniform scanner backgrounds can be pink or blue as well as gray, so
    # color alone is insufficient. Require local structure with a color cue;
    # faint, structured pixels remain possible tissue for review.
    possible = valid & (mean < 253) & (((sat > 8) & (texture > 2)) |
                                        ((sat > 4) & (mean < 240) & (texture > 5)))
    confident = valid & (mean < 253) & (((sat > 12) & (texture > 3)) |
                                         ((mean < 220) & (texture > 8)))
    return possible, confident


def robust_z(values):
    x = np.asarray(values, dtype=float)
    med = np.nanmedian(x)
    mad = np.nanmedian(np.abs(x - med)) * 1.4826
    if not np.isfinite(mad) or mad < 1e-9:
        mad = np.nanstd(x)
    if not np.isfinite(mad) or mad < 1e-9:
        return np.zeros_like(x)
    return (x - med) / mad


def overview_stripe_candidates(thumb, tissue_mask):
    """Find coherent extreme row/column signals for review, never removal."""
    gray=cv2.cvtColor(thumb,cv2.COLOR_RGB2GRAY).astype(float)
    row_pos=[]; row_val=[]; col_pos=[]; col_val=[]
    for y in range(gray.shape[0]):
        m=tissue_mask[y]
        if m.mean()>=.15: row_pos.append(y); row_val.append(float(np.median(gray[y][m])))
    for x in range(gray.shape[1]):
        m=tissue_mask[:,x]
        if m.mean()>=.15: col_pos.append(x); col_val.append(float(np.median(gray[:,x][m])))
    rz=robust_z(row_val) if len(row_val)>4 else np.zeros(len(row_val))
    cz=robust_z(col_val) if len(col_val)>4 else np.zeros(len(col_val))
    row_ok=bool(len(rz) and np.max(np.abs(rz))>8 and np.mean(np.abs(rz)>4)>=.05)
    col_ok=bool(len(cz) and np.max(np.abs(cz))>8 and np.mean(np.abs(cz)>4)>=.05)
    rows=[int(row_pos[k]) for k in np.where(np.abs(rz)>8)[0]] if row_ok else []
    cols=[int(col_pos[k]) for k in np.where(np.abs(cz)>8)[0]] if col_ok else []
    return rows,cols,float(np.max(np.abs(rz))) if len(rz) else 0.,float(np.max(np.abs(cz))) if len(cz) else 0.


def color_metrics(rgb, mask):
    a = np.asarray(rgb, dtype=np.uint8)
    if not mask.any():
        return {"mean_brightness": np.nan, "dark_fraction": np.nan,
                "hematoxylin_od_median": np.nan, "eosin_od_median": np.nan,
                "green_cyan_fraction": 0.0, "pale_fraction": 0.0}
    pix = a[mask]
    hsv = cv2.cvtColor(a, cv2.COLOR_RGB2HSV)
    # Vivid green/cyan is outside the usual H&E palette and is a review cue,
    # never an automatic exclusion criterion.
    non_he = mask & (hsv[..., 1] >= 115) & (hsv[..., 0] >= 35) & (hsv[..., 0] <= 105)
    gray = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY)
    od = -np.log((a.astype(np.float32) + 1.0) / 256.0)
    h = od @ np.array([0.65, 0.70, 0.29], dtype=np.float32)
    e = od @ np.array([0.07, 0.99, 0.11], dtype=np.float32)
    return {"mean_brightness": float(np.median(gray[mask])),
            "dark_fraction": float((gray[mask] < 100).mean()),
            "hematoxylin_od_median": float(np.median(h[mask])),
            "eosin_od_median": float(np.median(e[mask])),
            "green_cyan_fraction": float(non_he.sum() / max(1, mask.sum())),
            "pale_fraction": float((gray[mask] > 245).mean())}


def focus_metrics(rgb, mask):
    gray = cv2.cvtColor(np.asarray(rgb, dtype=np.uint8), cv2.COLOR_RGB2GRAY)
    if mask.sum() < 32:
        return np.nan, np.nan
    lap = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    return float(lap[mask].var()), float(np.mean(gx[mask]**2 + gy[mask]**2))


def circular_clear_hole(rgb, tissue_mask):
    """Flag large near-circular pale holes for review (may be biology/lumen)."""
    gray = cv2.cvtColor(np.asarray(rgb, dtype=np.uint8), cv2.COLOR_RGB2GRAY)
    pale = (gray > 238).astype(np.uint8)
    pale[0, :] = pale[-1, :] = 0
    pale[:, 0] = pale[:, -1] = 0
    n, labels, stats, _ = cv2.connectedComponentsWithStats(pale, 8)
    total = max(1, int(tissue_mask.sum()))
    best = 0.0
    for k in range(1, n):
        area = int(stats[k, cv2.CC_STAT_AREA])
        if area < 150:
            continue
        component = (labels == k).astype(np.uint8)
        contours, _ = cv2.findContours(component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        cnt = max(contours, key=cv2.contourArea)
        perimeter = cv2.arcLength(cnt, True)
        circularity = 4 * math.pi * area / max(1e-6, perimeter**2)
        tissue_ring = cv2.dilate(component, np.ones((5, 5), np.uint8), iterations=1).astype(bool) & tissue_mask
        if circularity >= 0.55 and tissue_ring.sum() >= max(20, area * .02):
            best = max(best, area / total)
    return float(best)


def get_crop(slide, x_um, y_um, size_um, target_mpp):
    p = slide.properties
    mppx = float(p[openslide.PROPERTY_NAME_MPP_X])
    mppy = float(p[openslide.PROPERTY_NAME_MPP_Y])
    downs = np.asarray(slide.level_downsamples, dtype=float)
    level = int(np.argmin(np.abs(mppx * downs - target_mpp)))
    actual_x, actual_y = mppx * downs[level], mppy * downs[level]
    side_x, side_y = max(8, int(round(size_um / actual_x))), max(8, int(round(size_um / actual_y)))
    x0_um = min(max(0.0, x_um), slide.dimensions[0] * mppx - side_x * actual_x)
    y0_um = min(max(0.0, y_um), slide.dimensions[1] * mppy - side_y * actual_y)
    x0, y0 = int(round(x0_um / mppx)), int(round(y0_um / mppy))
    rw = min(side_x, max(1, int(math.ceil((slide.dimensions[0] - x0) / downs[level]))))
    rh = min(side_y, max(1, int(math.ceil((slide.dimensions[1] - y0) / downs[level]))))
    return np.asarray(slide.read_region((x0, y0), level, (rw, rh)).convert("RGB")), actual_x, actual_y


def review_subtiles(slide, row, tile, quadrants=(0,1,2,3), reference_sample=False):
    out = []
    for q in quadrants:
        qx,qy=q%2,q//2
        x_um = float(tile["x0_um"]) + qx * FINE_TILE_UM
        y_um = float(tile["y0_um"]) + qy * FINE_TILE_UM
        rgb, ax, ay = get_crop(slide, x_um, y_um, FINE_TILE_UM, FINE_MPP)
        poss, conf = mask_tissue(rgb)
        fv, ten = focus_metrics(rgb, conf)
        cm = color_metrics(rgb, conf)
        out.append({"slide_id": str(row.slide_id), "grid_i": int(tile["grid_i"]),
                    "grid_j": int(tile["grid_j"]), "sub_i": qx, "sub_j": qy,
                    "x0_um": x_um, "y0_um": y_um,"reference_sample":bool(reference_sample),
                    "possible_tissue_fraction": float(poss.mean()),
                    "confident_tissue_fraction": float(conf.mean()),
                    "focus_laplacian_var": fv, "focus_tenengrad": ten,
                    "read_mpp_x": ax, "read_mpp_y": ay, **cm})
    return out


def process_slide(row_dict, out_root, phase, severe_focus_threshold):
    row = SimpleNamespace(**row_dict)
    sid = str(row.slide_id)
    path = Path(str(row.raw_path))
    base = {"slide_id": sid, "patient_id": str(row.patient_id)}
    slide = None
    try:
        if not path.exists():
            raise FileNotFoundError("raw WSI path does not exist")
        slide = openslide.OpenSlide(str(path))
        w0, h0 = slide.dimensions
        props = slide.properties
        mppx = float(props.get(openslide.PROPERTY_NAME_MPP_X, row.mpp_x))
        mppy = float(props.get(openslide.PROPERTY_NAME_MPP_Y, row.mpp_y))
        thumb = np.asarray(slide.get_thumbnail((THUMB_MAX, THUMB_MAX)).convert("RGB"))
        possible_thumb, confident_thumb = mask_tissue(thumb)
        stripe_rows,stripe_cols,row_stripe_peak,col_stripe_peak=overview_stripe_candidates(thumb,confident_thumb)
        scale_x, scale_y = w0 / thumb.shape[1], h0 / thumb.shape[0]
        cols, rows = math.ceil(w0 * mppx / TILE_UM), math.ceil(h0 * mppy / TILE_UM)
        downs = np.asarray(slide.level_downsamples, dtype=float)
        level = int(np.argmin(np.abs(mppx * downs - SCREEN_MPP)))
        actual_mpp = mppx * downs[level]
        tile_px = max(8, int(round(TILE_UM / actual_mpp)))
        records = []
        for j in range(rows):
            for i in range(cols):
                x_um, y_um = i * TILE_UM, j * TILE_UM
                x0, y0 = int(round(x_um / mppx)), int(round(y_um / mppy))
                rw = min(tile_px, max(1, int(math.ceil((w0 - x0) / downs[level]))))
                rh = min(tile_px, max(1, int(math.ceil((h0 - y0) / downs[level]))))
                tx1 = max(0, int(x0 / scale_x)); tx2 = min(thumb.shape[1], max(tx1 + 1, int(math.ceil((x0 + rw*downs[level]) / scale_x))))
                ty1 = max(0, int(y0 / scale_y)); ty2 = min(thumb.shape[0], max(ty1 + 1, int(math.ceil((y0 + rh*downs[level]) / scale_y))))
                thumb_possible = possible_thumb[ty1:ty2, tx1:tx2]
                thumb_conf = confident_thumb[ty1:ty2, tx1:tx2]
                tf, cf = float(thumb_possible.mean()) if thumb_possible.size else 0.0, float(thumb_conf.mean()) if thumb_conf.size else 0.0
                area = max(0, min(TILE_UM, w0*mppx-x_um)/1000) * max(0, min(TILE_UM, h0*mppy-y_um)/1000)
                rec = {"slide_id": sid, "patient_id": str(row.patient_id), "grid_i": i, "grid_j": j,
                       "x0_um": x_um, "y0_um": y_um, "center_x_um": x_um + TILE_UM/2,
                       "center_y_um": y_um + TILE_UM/2,
                       "tile_area_mm2": area, "tissue_fraction_thumb": tf,
                       "confident_fraction_thumb": cf, "screen_mpp_um_px": actual_mpp}
                # Skip expensive tile reads when the overview is unmistakably background.
                if tf < .015:
                    rec.update({"state_preliminary": "background", "possible_tissue_fraction": 0.0,
                                "confident_tissue_fraction": 0.0, "focus_laplacian_var": np.nan,
                                "focus_tenengrad": np.nan, "mean_brightness": np.nan,
                                "dark_fraction": np.nan, "hematoxylin_od_median": np.nan,
                                "eosin_od_median": np.nan, "green_cyan_fraction": 0.,
                                "pale_fraction": np.nan, "bubble_or_lumen_fraction": 0.})
                else:
                    rgb = np.asarray(slide.read_region((x0, y0), level, (rw, rh)).convert("RGB"))
                    poss, conf = mask_tissue(rgb)
                    fv, ten = focus_metrics(rgb, conf)
                    cm = color_metrics(rgb, conf)
                    rec.update({"state_preliminary": "tissue", "possible_tissue_fraction": float(poss.mean()),
                                "confident_tissue_fraction": float(conf.mean()), "focus_laplacian_var": fv,
                                "focus_tenengrad": ten, "bubble_or_lumen_fraction": circular_clear_hole(rgb, poss), **cm})
                records.append(rec)
        df = pd.DataFrame(records)
        tissue = df.possible_tissue_fraction.ge(.02)
        assess = tissue & df.confident_tissue_fraction.ge(.20)
        for metric, zcol in [("focus_laplacian_var", "focus_robust_z"),
                             ("hematoxylin_od_median", "hematoxylin_robust_z"),
                             ("eosin_od_median", "eosin_robust_z"),
                             ("mean_brightness", "brightness_robust_z")]:
            z = np.full(len(df), np.nan)
            vals = df.loc[assess, metric].to_numpy(float)
            z[assess.to_numpy()] = robust_z(vals)
            df[zcol] = z
        df["review_reasons"] = ""
        def add_reason(mask, label):
            mask = pd.Series(mask, index=df.index).fillna(False)
            df.loc[mask, "review_reasons"] = df.loc[mask, "review_reasons"].map(lambda s: (s + "; " if s else "") + label)
        add_reason(tissue & ~assess, "low-signal tissue; retain pending review")
        add_reason(assess & ((df.focus_laplacian_var < 100) | (df.focus_robust_z <= -2.5)), "possible blur/defocus")
        add_reason(assess & ((df.hematoxylin_robust_z.abs() >= 4.5) | (df.eosin_robust_z.abs() >= 4.5)), "stain outlier")
        add_reason(assess & (df.green_cyan_fraction >= .01), "possible foreign color/mark")
        add_reason(assess & (df.bubble_or_lumen_fraction >= .05), "possible bubble or clear lumen")
        add_reason(assess & df.confident_tissue_fraction.ge(.50) & (df.brightness_robust_z.abs() >= 4.0), "possible over/underexposure")
        add_reason(assess & (df.dark_fraction >= .90), "possible fold, dense tissue, or over-stain")
        # A single tile-to-tile intensity jump is too confounded by biology.
        # Only coherent extreme tissue rows/columns from the WSI overview flag tiles.
        stripe_tile=np.zeros(len(df),bool)
        for y in stripe_rows:
            stripe_tile |= df.grid_j.eq(int((y*scale_y*mppy)//TILE_UM)).to_numpy()
        for x in stripe_cols:
            stripe_tile |= df.grid_i.eq(int((x*scale_x*mppx)//TILE_UM)).to_numpy()
        add_reason(stripe_tile & tissue,"possible scan stripe; coherent overview row/column signal")
        df["qc_assessable"] = assess
        df["state"] = np.select([~tissue, tissue & ~assess, df.review_reasons.ne("")],
                                ["background", "review", "review"], default="eligible")
        # Pilot phase never removes tiles automatically. Full phase only excludes
        # strict blur candidates after all four 128-um subtiles corroborate blur.
        candidate = assess & (df.focus_laplacian_var < 100) & (df.focus_robust_z <= -2.5)
        fine_rows = []
        if candidate.any():
            for t in df.loc[candidate].itertuples(index=False):
                tr = t._asdict()
                fine_rows.extend(review_subtiles(slide, row, tr))
        # Use random typical-tissue subtiles as an independent high-resolution
        # focus reference; candidate subtiles alone cannot define their baseline.
        refmask=assess & ~candidate
        ref_n=min(32,int(refmask.sum()))
        if ref_n:
            seed=int.from_bytes(hashlib.sha256(sid.encode()).digest()[:4],"little")+SEED
            rng=np.random.default_rng(seed)
            refs=df.loc[refmask].sample(n=ref_n,random_state=seed % (2**32-1))
            for t in refs.itertuples(index=False):
                tr=t._asdict(); q=int(rng.integers(0,4))
                fine_rows.extend(review_subtiles(slide,row,tr,quadrants=(q,),reference_sample=True))
        if fine_rows:
            fine = pd.DataFrame(fine_rows)
            fine["fine_focus_robust_z"] = np.nan
            ref_values=fine.loc[fine.reference_sample & fine.confident_tissue_fraction.ge(.20),"focus_laplacian_var"].to_numpy(float)
            if len(ref_values)>=10:
                med=float(np.nanmedian(ref_values)); mad=float(np.nanmedian(np.abs(ref_values-med))*1.4826)
                scale=max(1e-9,mad if np.isfinite(mad) and mad>1e-9 else float(np.nanstd(ref_values)))
                fine.loc[:,"fine_focus_robust_z"]=(fine.focus_laplacian_var.to_numpy(float)-med)/scale
            candidates_fine=fine[~fine.reference_sample]
            fine_summary = candidates_fine.groupby(["slide_id","grid_i","grid_j"]).agg(
                fine_median_focus=("focus_laplacian_var","median"),
                fine_low_focus_fraction=("fine_focus_robust_z",lambda x: float((x <= -2.5).mean())),
                fine_assessable_subtiles=("confident_tissue_fraction",lambda x: int((x >= .20).sum()))).reset_index()
            df = df.merge(fine_summary, on=["slide_id","grid_i","grid_j"], how="left", validate="one_to_one")
        else:
            fine = pd.DataFrame(columns=["slide_id","grid_i","grid_j","sub_i","sub_j"])
            df["fine_median_focus"] = np.nan; df["fine_low_focus_fraction"] = np.nan; df["fine_assessable_subtiles"] = 0
        if severe_focus_threshold is not None and phase == "full":
            confirmed = (df.focus_laplacian_var < severe_focus_threshold) & df.fine_low_focus_fraction.ge(.75) & df.fine_assessable_subtiles.ge(3)
            df.loc[confirmed, "state"] = "exclude"
            add_reason(confirmed, "high-confidence blur: macro tile and >=3/4 fine subtiles")
        # Per-slide mapping as compact label raster. 0=background, 1=eligible,
        # 2=exclude, 3=review.
        labels = np.zeros((rows, cols), np.uint8)
        codes = {"background":0,"eligible":1,"exclude":2,"review":3}
        for rr in df.itertuples(index=False): labels[rr.grid_j,rr.grid_i] = codes[rr.state]
        priv = Path(out_root)/"private"
        (priv/"masks").mkdir(parents=True,exist_ok=True); (priv/"overlays").mkdir(parents=True,exist_ok=True)
        np.savez_compressed(priv/"masks"/f"{sid}.npz", labels=labels, tile_um=TILE_UM,
                            width_level0=w0,height_level0=h0,mpp_x=mppx,mpp_y=mppy)
        vis = Image.fromarray(thumb).convert("RGBA")
        overlay = Image.new("RGBA", vis.size, (0,0,0,0)); draw=ImageDraw.Draw(overlay)
        colors={"background":(170,170,170,18),"eligible":(30,155,90,25),"exclude":(220,25,35,165),"review":(255,165,0,105)}
        for rr in df.itertuples(index=False):
            xa=int(rr.grid_i*TILE_UM/mppx/scale_x); ya=int(rr.grid_j*TILE_UM/mppy/scale_y)
            xb=int(min((rr.grid_i+1)*TILE_UM,w0*mppx)/mppx/scale_x); yb=int(min((rr.grid_j+1)*TILE_UM,h0*mppy)/mppy/scale_y)
            col=colors[rr.state]; draw.rectangle((xa,ya,xb,yb),fill=col,outline=col[:3]+(130,),width=1)
        Image.alpha_composite(vis,overlay).convert("RGB").save(priv/"overlays"/f"{sid}_qc.jpg",quality=88)
        counts=df.state.value_counts().to_dict()
        conf_area=float((df.confident_tissue_fraction*df.tile_area_mm2).sum())
        eligible_area=float(df.loc[df.state.eq("eligible"),"confident_tissue_fraction"].mul(df.loc[df.state.eq("eligible"),"tile_area_mm2"]).sum())
        possible_area=float((df.possible_tissue_fraction*df.tile_area_mm2).sum())
        summary={**base,"read_status":"ok","width_level0":w0,"height_level0":h0,"mpp_x":mppx,"mpp_y":mppy,
                 "objective_power":props.get(openslide.PROPERTY_NAME_OBJECTIVE_POWER),"tile_um":TILE_UM,
                 "n_tiles":len(df),"n_background":int(counts.get("background",0)),
                 "n_eligible":int(counts.get("eligible",0)),"n_exclude":int(counts.get("exclude",0)),
                 "n_review":int(counts.get("review",0)),"possible_tissue_area_mm2":possible_area,
                 "confident_tissue_area_mm2":conf_area,"eligible_confident_area_mm2":eligible_area,
                 "excluded_confident_area_mm2":float(df.loc[df.state.eq("exclude"),"confident_tissue_fraction"].mul(df.loc[df.state.eq("exclude"),"tile_area_mm2"]).sum()),
                 "review_confident_area_mm2":float(df.loc[df.state.eq("review"),"confident_tissue_fraction"].mul(df.loc[df.state.eq("review"),"tile_area_mm2"]).sum()),
                 "focus_review_tiles":int(df.review_reasons.str.contains("blur",na=False).sum()),
                 "stain_review_tiles":int(df.review_reasons.str.contains("stain",na=False).sum()),
                 "mark_review_tiles":int(df.review_reasons.str.contains("foreign color",na=False).sum()),
                 "bubble_review_tiles":int(df.review_reasons.str.contains("bubble",na=False).sum()),
                 "possible_scan_stripe":bool(stripe_rows or stripe_cols),
                 "stripe_review_tiles":int(df.review_reasons.str.contains("scan stripe",na=False).sum()),
                 "row_stripe_peak_robust_z":row_stripe_peak,"col_stripe_peak_robust_z":col_stripe_peak}
        slide.close()
        return summary, df, fine, {"sid":sid,"thumb":thumb,"df":df,"raw_path":str(path),"mppx":mppx,"mppy":mppy}
    except Exception as e:
        if slide is not None:
            try: slide.close()
            except Exception: pass
        return {**base,"read_status":"error","read_error":repr(e),"traceback":traceback.format_exc(limit=2)}, pd.DataFrame(), pd.DataFrame(), None


def worker(payload):
    return process_slide(*payload)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--source-root",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--phase",choices=["pilot","full"],required=True)
    ap.add_argument("--pilot-file",type=Path)
    ap.add_argument("--severe-focus-threshold",type=float,default=None)
    ap.add_argument("--workers",type=int,default=1)
    a=ap.parse_args(); a.out.mkdir(parents=True,exist_ok=True)
    manifest=pd.read_csv(a.source_root/"assembled/pilot_manifest.csv")
    if a.phase=="pilot":
        pfile=a.pilot_file or a.source_root.parent/"ten_wsi_CVS_wsi_qc_v1/private/pilot_selection.csv"
        if not pfile.exists(): raise FileNotFoundError("pilot slide list not found; pass --pilot-file")
        ids=set(pd.read_csv(pfile).slide_id.astype(str))
        selected=manifest[manifest.slide_id.astype(str).isin(ids)].copy()
        if len(selected)!=20: raise ValueError(f"pilot list expected 20 slides; got {len(selected)}")
        p=a.out/"private"; p.mkdir(parents=True,exist_ok=True); selected[["slide_id"]].to_csv(p/"pilot_selection.csv",index=False)
    elif a.pilot_file:
        ids=set(pd.read_csv(a.pilot_file).slide_id.astype(str)); selected=manifest[manifest.slide_id.astype(str).isin(ids)].copy()
    else: selected=manifest.copy()
    payloads=[(r._asdict(),str(a.out),a.phase,a.severe_focus_threshold) for r in selected.itertuples(index=False)]
    summaries=[]; tiles=[]; fines=[]; infos=[]
    with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers) as pool:
        for n,res in enumerate(pool.map(worker,payloads),1):
            summary,df,fine,info=res; summaries.append(summary)
            if not df.empty: tiles.append(df)
            if not fine.empty: fines.append(fine)
            if info is not None: infos.append(info)
            print(f"{a.phase}: {n}/{len(payloads)} slides; status={summary['read_status']}; tiles={summary.get('n_tiles',0)}",flush=True)
    priv=a.out/"private"; priv.mkdir(parents=True,exist_ok=True)
    sd=pd.DataFrame(summaries); sd.to_csv(priv/f"wsi_tile_summary_{a.phase}_private.csv",index=False)
    td=pd.concat(tiles,ignore_index=True) if tiles else pd.DataFrame()
    if not td.empty:
        td.to_parquet(priv/f"tile_metrics_{a.phase}_private.parquet",index=False)
        td.to_csv(priv/f"tile_metrics_{a.phase}_private.csv.gz",index=False,compression="gzip")
    fd=pd.concat(fines,ignore_index=True) if fines else pd.DataFrame()
    if not fd.empty:
        fd.to_parquet(priv/f"fine_subtile_metrics_{a.phase}_private.parquet",index=False)
        fd.to_csv(priv/f"fine_subtile_metrics_{a.phase}_private.csv.gz",index=False,compression="gzip")
    config={"phase":a.phase,"tile_um":TILE_UM,"screen_target_mpp_um_px":SCREEN_MPP,
            "fine_tile_um":FINE_TILE_UM,"fine_target_mpp_um_px":FINE_MPP,"overview_max_side_px":THUMB_MAX,
            "possible_tissue_mask":"mean<253 and ((saturation>8 and local 5x5 luminance SD>2) or (saturation>4 and mean<240 and SD>5)); confident uses ((saturation>12 and SD>3) or (mean<220 and SD>8))",
            "background_possible_tissue_fraction_lt":0.015,"tissue_possible_fraction_gte":0.02,
            "minimum_confident_coverage_for_focus_stain":0.20,"focus_review_abs_laplacian_lt":100,
            "focus_review_robust_z_lte":-2.5,"stain_review_abs_robust_z_gte":4.5,
            "green_cyan_review_fraction_gte":0.01,"bubble_or_lumen_review_area_fraction_gte":0.05,
            "overview_stripe_peak_robust_z_gte":8.0,"overview_stripe_fraction_abs_z4_gte":0.05,
            "severe_focus_threshold":a.severe_focus_threshold,
            "pilot_seed":SEED,"workers":a.workers}
    (priv/f"run_config_{a.phase}.json").write_text(json.dumps(config,ensure_ascii=False,indent=2))
    print(json.dumps({"phase":a.phase,"slides":len(sd),"read_ok":int(sd.read_status.eq("ok").sum()),
                      "tiles":len(td),"fine_review_subtiles":len(fd),"out":str(a.out)},ensure_ascii=False))


if __name__=="__main__": main()
