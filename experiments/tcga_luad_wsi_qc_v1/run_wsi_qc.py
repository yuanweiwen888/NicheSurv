#!/usr/bin/env python3
"""Read-only raw-WSI QC pass for TCGA-LUAD.

The workflow writes all patient/slide/coordinate-level outputs to the private
experiment directory on the analysis server. It never edits source WSIs.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import traceback
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import openslide
import pandas as pd
from PIL import Image, ImageDraw, ImageFont


TILE_UM = 500.0
TARGET_MPP = 2.0
THUMB_MAX = 2200
SEED = 20261129


def tissue_mask(rgb: np.ndarray, mode: str = "confident") -> np.ndarray:
    a = np.asarray(rgb, dtype=np.uint8)
    mx, mn = a.max(axis=2), a.min(axis=2)
    mean = a.mean(axis=2)
    sat = mx.astype(np.int16) - mn.astype(np.int16)
    # Keep two masks: the possible mask prevents pale/low-density tissue from
    # being silently dropped; the confident mask supports focus/stain metrics.
    # OpenSlide returns RGB=(0,0,0) outside slide bounds. Exclude these pixels
    # explicitly so edge padding cannot masquerade as dark tissue/fold.
    valid = mean > 8
    if mode == "possible":
        return valid & (((sat > 5) & (mean < 252)) | (mean < 230))
    return valid & (((sat > 12) & (mean < 250)) | (mean < 185))


def robust_z(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    med = np.nanmedian(x)
    mad = np.nanmedian(np.abs(x - med)) * 1.4826
    if not np.isfinite(mad) or mad < 1e-9:
        mad = np.nanstd(x)
    if not np.isfinite(mad) or mad < 1e-9:
        return np.zeros_like(x)
    return (x - med) / mad


def stain_od(rgb: np.ndarray, mask: np.ndarray):
    a = np.asarray(rgb, dtype=np.float32)
    od = -np.log((a + 1.0) / 256.0)
    h = od @ np.array([0.65, 0.70, 0.29], dtype=np.float32)
    e = od @ np.array([0.07, 0.99, 0.11], dtype=np.float32)
    if not mask.any():
        return np.nan, np.nan
    return float(np.median(h[mask])), float(np.median(e[mask]))


def focus_metrics(rgb: np.ndarray):
    a = np.asarray(rgb, dtype=np.uint8)
    gray = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY)
    mask = tissue_mask(a)
    if mask.sum() < 64:
        return {"focus_laplacian_var": np.nan, "focus_tenengrad": np.nan,
                "tile_tissue_fraction_hr": float(mask.mean()),
                "dark_tissue_fraction": np.nan, "hematoxylin_od_median": np.nan,
                "eosin_od_median": np.nan}
    lap = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    inner = mask.copy()
    inner[[0, -1], :] = False
    inner[:, [0, -1]] = False
    if inner.sum() < 64:
        inner = mask
    h, e = stain_od(a, mask)
    return {"focus_laplacian_var": float(np.var(lap[inner])),
            "focus_tenengrad": float(np.mean(gx[inner] ** 2 + gy[inner] ** 2)),
            "tile_tissue_fraction_hr": float(mask.mean()),
            "dark_tissue_fraction": float((gray[mask] < 100).mean()),
            "hematoxylin_od_median": h, "eosin_od_median": e}


def choose_pilot(manifest: pd.DataFrame, source: Path, n: int = 20) -> pd.DataFrame:
    """Fixed-seed sample: include all lower-mag slides and span historical focus.

    Historical focus is used only to cover the image-quality range in the
    pilot, not to define the new QC threshold or use clustering performance.
    """
    qpath = source.parent / "ten_wsi_CVS_qc_fusion_diagnosis_v1/neighborhood_qc_metrics_private.parquet"
    old = pd.read_parquet(qpath, columns=["slide_id", "center_focus_laplacian_var_64"])
    focus = old.groupby("slide_id").center_focus_laplacian_var_64.median().rename("historical_median_focus")
    tab = manifest.merge(focus, left_on="slide_id", right_index=True, how="left")
    lowmag = tab[pd.to_numeric(tab.mpp_x, errors="coerce") >= 0.35]
    keep = list(lowmag.index)
    remaining = tab.drop(index=keep).copy()
    remaining["focus_bin"] = pd.qcut(remaining.historical_median_focus.rank(method="first"), 4, labels=False)
    rng = np.random.default_rng(SEED)
    need = max(0, n - len(keep))
    counts = [need // 4 + (i < need % 4) for i in range(4)]
    area_rank = remaining.tissue_area_mm2.rank(pct=True)
    remaining["area_bin"] = pd.cut(area_rank, [0, 1/3, 2/3, 1], include_lowest=True, labels=False)
    chosen = []
    for b, count in enumerate(counts):
        group = remaining[remaining.focus_bin == b]
        if not count or group.empty:
            continue
        # Sample across the available tissue-area range, then fill any quota.
        picks = []
        for ab in range(3):
            g = group[group.area_bin == ab]
            if len(picks) < count and len(g):
                picks.extend(rng.choice(g.index.to_numpy(), size=1, replace=False).tolist())
        left = group.drop(index=picks)
        if len(picks) < count:
            picks.extend(rng.choice(left.index.to_numpy(), size=min(count-len(picks),len(left)), replace=False).tolist())
        chosen.extend(picks)
    if len(keep) + len(chosen) > n:
        chosen = chosen[:n-len(keep)]
    idx = keep + chosen
    out = tab.loc[idx].copy()
    out["pilot_sample_seed"] = SEED
    out["pilot_sampling_reason"] = np.where(pd.to_numeric(out.mpp_x) >= .35,
        "all available lower-magnification scans included", "fixed-seed sample across historical focus quartiles and tissue-area strata")
    return out.reset_index(drop=True)


def rowcol_stripe_metrics(thumb: np.ndarray, mask: np.ndarray):
    gray = cv2.cvtColor(thumb, cv2.COLOR_RGB2GRAY).astype(float)
    row_means, col_means = [], []
    for y in range(gray.shape[0]):
        m = mask[y]
        if m.mean() >= .15:
            row_means.append(float(np.median(gray[y][m])))
    for x in range(gray.shape[1]):
        m = mask[:, x]
        if m.mean() >= .15:
            col_means.append(float(np.median(gray[:, x][m])))
    rz = np.abs(robust_z(np.asarray(row_means))) if len(row_means) > 4 else np.array([])
    cz = np.abs(robust_z(np.asarray(col_means))) if len(col_means) > 4 else np.array([])
    return {"row_band_extreme_fraction": float(np.mean(rz > 4)) if len(rz) else 0.0,
            "col_band_extreme_fraction": float(np.mean(cz > 4)) if len(cz) else 0.0,
            "row_band_peak_robust_z": float(np.max(rz)) if len(rz) else 0.0,
            "col_band_peak_robust_z": float(np.max(cz)) if len(cz) else 0.0}


def process_slide(row, out_root: Path, focus_threshold: float | None):
    sid = str(row.slide_id)
    spath = Path(str(row.raw_path))
    base = {"slide_id": sid, "patient_id": str(row.patient_id), "raw_path": str(spath),
            "file_exists": spath.exists(), "file_size_bytes_observed": spath.stat().st_size if spath.exists() else 0,
            "file_size_bytes_manifest": int(row.file_size_bytes), "manifest_width_level0": int(row.width_level0),
            "manifest_height_level0": int(row.height_level0), "manifest_mpp_x": float(row.mpp_x),
            "manifest_mpp_y": float(row.mpp_y)}
    if not spath.exists():
        return {**base, "read_status": "missing"}, [], None
    slide = None
    try:
        slide = openslide.OpenSlide(str(spath))
        w0, h0 = slide.dimensions
        props = slide.properties
        mppx = float(props.get(openslide.PROPERTY_NAME_MPP_X, row.mpp_x))
        mppy = float(props.get(openslide.PROPERTY_NAME_MPP_Y, row.mpp_y))
        obj = props.get(openslide.PROPERTY_NAME_OBJECTIVE_POWER)
        thumb = np.asarray(slide.get_thumbnail((THUMB_MAX, THUMB_MAX)).convert("RGB"))
        tmask_possible = tissue_mask(thumb, "possible")
        tmask_confident = tissue_mask(thumb, "confident")
        thumb_scale_x = w0 / thumb.shape[1]
        thumb_scale_y = h0 / thumb.shape[0]
        tile_cols = int(math.ceil(w0 * mppx / TILE_UM))
        tile_rows = int(math.ceil(h0 * mppy / TILE_UM))
        down = np.asarray(slide.level_downsamples, dtype=float)
        level_mpp = mppx * down
        level = int(np.argmin(np.abs(level_mpp - TARGET_MPP)))
        actual_mpp = float(level_mpp[level])
        rsize = max(32, int(round(TILE_UM / actual_mpp)))
        region_rows = []
        tile_tissue_area_mm2 = 0.0
        tile_possible_area_mm2 = 0.0
        for j in range(tile_rows):
            for i in range(tile_cols):
                x_um, y_um = i*TILE_UM, j*TILE_UM
                x1 = int(round(x_um / mppx)); y1 = int(round(y_um / mppy))
                x2 = int(round(min((i+1)*TILE_UM, w0*mppx) / mppx))
                y2 = int(round(min((j+1)*TILE_UM, h0*mppy) / mppy))
                tx1 = max(0, int(x1 / thumb_scale_x)); tx2 = min(thumb.shape[1], max(tx1+1, int(np.ceil(x2 / thumb_scale_x))))
                ty1 = max(0, int(y1 / thumb_scale_y)); ty2 = min(thumb.shape[0], max(ty1+1, int(np.ceil(y2 / thumb_scale_y))))
                tm = tmask_possible[ty1:ty2, tx1:tx2]
                cm = tmask_confident[ty1:ty2, tx1:tx2]
                tf = float(tm.mean()) if tm.size else 0.0
                ctf = float(cm.mean()) if cm.size else 0.0
                area_weight = (max(0, x2-x1)*mppx/1000) * (max(0, y2-y1)*mppy/1000)
                tissue_area = ctf*area_weight
                possible_area = tf*area_weight
                tile_tissue_area_mm2 += tissue_area
                tile_possible_area_mm2 += possible_area
                item = {"slide_id": sid, "patient_id": str(row.patient_id), "grid_i": i, "grid_j": j,
                        "x0_um": x_um, "y0_um": y_um, "center_x_um": min((i+.5)*TILE_UM,w0*mppx),
                        "center_y_um": min((j+.5)*TILE_UM,h0*mppy), "tissue_fraction_thumb": tf,
                        "possible_tissue_fraction_thumb": tf, "confident_tissue_fraction_thumb": ctf,
                        "tile_square_area_mm2": area_weight, "estimated_tissue_area_mm2": tissue_area,
                        "possible_tissue_area_mm2": possible_area,
                        "region_state": "background" if tf < .02 else "retain", "read_level": level,
                        "read_mpp_um_px": actual_mpp}
                if tf >= .02:
                    rw = max(1, min(rsize, int(math.ceil(max(1,w0-x1)/down[level]))))
                    rh = max(1, min(rsize, int(math.ceil(max(1,h0-y1)/down[level]))))
                    rgb = np.asarray(slide.read_region((x1, y1), level, (rw, rh)).convert("RGB"))
                    item.update(focus_metrics(rgb))
                else:
                    item.update({"focus_laplacian_var": np.nan, "focus_tenengrad": np.nan,
                                 "tile_tissue_fraction_hr": 0., "dark_tissue_fraction": np.nan,
                                 "hematoxylin_od_median": np.nan, "eosin_od_median": np.nan})
                region_rows.append(item)
        rdf = pd.DataFrame(region_rows)
        tissue_ix = rdf.region_state.ne("background")
        tfocus = rdf.loc[tissue_ix, "focus_laplacian_var"].to_numpy(float)
        th = rdf.loc[tissue_ix, "hematoxylin_od_median"].to_numpy(float)
        te = rdf.loc[tissue_ix, "eosin_od_median"].to_numpy(float)
        rdf["focus_within_slide_robust_z"] = np.nan
        rdf["hematoxylin_within_slide_robust_z"] = np.nan
        rdf["eosin_within_slide_robust_z"] = np.nan
        rdf.loc[tissue_ix, "focus_within_slide_robust_z"] = robust_z(tfocus)
        rdf.loc[tissue_ix, "hematoxylin_within_slide_robust_z"] = robust_z(th)
        rdf.loc[tissue_ix, "eosin_within_slide_robust_z"] = robust_z(te)
        assessable = tissue_ix & rdf.tile_tissue_fraction_hr.ge(.20)
        rdf["qc_assessable"] = assessable
        rdf["qc_assessment_note"] = np.where(tissue_ix & ~assessable,
            "low tissue coverage: focus/stain metrics not used for exclusion", "")
        rdf["focus_candidate"] = assessable & (rdf.focus_within_slide_robust_z <= -2.5)
        rdf["stain_candidate"] = assessable & ((rdf.hematoxylin_within_slide_robust_z.abs() >= 4.5) |
                                                (rdf.eosin_within_slide_robust_z.abs() >= 4.5))
        # Dark tissue is retained as a descriptive signal only: darkness alone
        # cannot distinguish a fold from normal lymphocyte-rich tumor/stroma.
        rdf["dark_tissue_descriptor"] = tissue_ix & (rdf.dark_tissue_fraction >= .35)
        # Diagnostic score only; thresholds for review/removal are controlled
        # separately and are never chosen by clustering results.
        rdf["focus_percentile_within_slide"] = np.nan
        if assessable.any():
            rdf.loc[assessable,"focus_percentile_within_slide"] = rdf.loc[assessable,"focus_laplacian_var"].rank(pct=True)*100
        stain_z = pd.concat([rdf.hematoxylin_within_slide_robust_z.abs(),
                             rdf.eosin_within_slide_robust_z.abs()],axis=1).max(axis=1)
        rdf["region_quality_score_0_100"] = np.clip(
            rdf.focus_percentile_within_slide.fillna(0)
            - 8*np.clip(stain_z.fillna(0)-2,0,3), 0, 100)
        rdf["region_state"] = np.select(
            [~tissue_ix, tissue_ix & ~rdf.tile_tissue_fraction_hr.ge(.20)],
            ["background", "low_signal_unassessed"], default="retain")
        rdf.loc[rdf.focus_candidate | rdf.stain_candidate, "region_state"] = "review"
        if focus_threshold is not None:
            # Automatic removal is intentionally conservative: the score must
            # pass the visually reviewed threshold and form a >=3-tile connected
            # component, avoiding deletion of isolated sparse/edge tissue.
            low = (assessable & rdf.focus_candidate & rdf.focus_laplacian_var.lt(focus_threshold)).to_numpy()
            labnum = np.zeros(len(rdf), np.int32)
            xy = np.column_stack([rdf.grid_j.to_numpy(int), rdf.grid_i.to_numpy(int)])
            maxy, maxx = int(rdf.grid_j.max())+1, int(rdf.grid_i.max())+1
            grid = np.zeros((maxy, maxx), np.uint8)
            grid[xy[:,0],xy[:,1]] = low.astype(np.uint8)
            nlab, labs, stats, _ = cv2.connectedComponentsWithStats(grid, connectivity=8)
            for k in range(1,nlab):
                if stats[k, cv2.CC_STAT_AREA] >= 3:
                    for jj,ii in np.argwhere(labs==k):
                        labnum[(rdf.grid_i.eq(ii)&rdf.grid_j.eq(jj)).to_numpy()] = k
            auto = labnum > 0
            rdf["auto_exclude"] = auto
            rdf.loc[auto, "region_state"] = "auto_exclude"
        else:
            rdf["auto_exclude"] = False
        rdf["review_reason"] = ""
        for col, label in [("focus_candidate","low local sharpness"),("stain_candidate","within-slide stain outlier")]:
            m = rdf[col].fillna(False)
            rdf.loc[m,"review_reason"] = rdf.loc[m,"review_reason"].map(lambda x: (x+"; " if x else "")+label)
        overview_dir = out_root / "private/slide_overviews"
        mask_dir = out_root / "private/region_masks"
        overview_dir.mkdir(parents=True, exist_ok=True); mask_dir.mkdir(parents=True, exist_ok=True)
        # One integer label per 500-um cell: 0 background, 1 retain, 2 review,
        # 3 auto-exclude, 4 low-signal/unassessed (kept, never auto-removed).
        labels = np.zeros((tile_rows,tile_cols), dtype=np.uint8)
        cmap = {"background":0,"retain":1,"review":2,"auto_exclude":3,"low_signal_unassessed":4}
        for r in rdf.itertuples(index=False): labels[r.grid_j,r.grid_i]=cmap[r.region_state]
        np.savez_compressed(mask_dir/f"{sid}.npz", labels=labels, tile_um=TILE_UM,
                            width_level0=w0,height_level0=h0,mpp_x=mppx,mpp_y=mppy)
        vis = Image.fromarray(thumb).convert("RGBA")
        overlay = Image.new("RGBA",vis.size,(0,0,0,0)); draw=ImageDraw.Draw(overlay)
        for r in rdf.itertuples(index=False):
            xa=int(r.grid_i*TILE_UM/mppx/thumb_scale_x); ya=int(r.grid_j*TILE_UM/mppy/thumb_scale_y)
            xb=int(min((r.grid_i+1)*TILE_UM,w0*mppx)/mppx/thumb_scale_x)
            yb=int(min((r.grid_j+1)*TILE_UM,h0*mppy)/mppy/thumb_scale_y)
            color={"background":(160,160,160,25),"retain":(35,160,95,25),"review":(255,170,0,105),"auto_exclude":(220,20,35,150),"low_signal_unassessed":(70,130,220,95)}[r.region_state]
            draw.rectangle([xa,ya,xb,yb], fill=color, outline=color[:3]+(150,), width=1)
        Image.alpha_composite(vis,overlay).convert("RGB").save(overview_dir/f"{sid}_qc.jpg",quality=88)
        stripe = rowcol_stripe_metrics(thumb,tmask_confident)
        medfocus = float(np.nanmedian(tfocus)) if len(tfocus) else np.nan
        q01 = float(np.nanquantile(tfocus,.01)) if len(tfocus) else np.nan
        q05 = float(np.nanquantile(tfocus,.05)) if len(tfocus) else np.nan
        n_tissue=int(tissue_ix.sum()); n_review=int(rdf.region_state.eq("review").sum()); n_auto=int(rdf.region_state.eq("auto_exclude").sum())
        area_total=float(w0*mppx/1000*h0*mppy/1000)
        summary={**base,"read_status":"ok","width_level0":w0,"height_level0":h0,"mpp_x":mppx,"mpp_y":mppy,
            "dimension_metadata_match":bool(w0==int(row.width_level0) and h0==int(row.height_level0)),
            "mpp_abs_delta_x":abs(mppx-float(row.mpp_x)),"mpp_abs_delta_y":abs(mppy-float(row.mpp_y)),
            "file_size_metadata_match":bool(spath.stat().st_size==int(row.file_size_bytes)),
            "objective_power":obj,"level_count":slide.level_count,"levels_downsample":json.dumps([float(x) for x in down]),
            "width_um":w0*mppx,"height_um":h0*mppy,"slide_area_mm2":area_total,
            "tissue_area_est_mm2":float(tile_tissue_area_mm2),"tissue_area_possible_mm2":float(tile_possible_area_mm2),
            "tissue_area_fraction":float(tile_tissue_area_mm2/area_total),"possible_tissue_area_fraction":float(tile_possible_area_mm2/area_total),
            "unassessable_tissue_area_mm2":float(rdf.loc[rdf.region_state.eq("low_signal_unassessed"),"possible_tissue_area_mm2"].sum()),
            "tile_um":TILE_UM,"tissue_tiles":n_tissue,"assessable_tiles":int(rdf.qc_assessable.sum()),
            "low_signal_unassessed_tiles":int(rdf.region_state.eq("low_signal_unassessed").sum()),
            "review_tiles":n_review,"auto_exclude_tiles":n_auto,
            "review_tissue_area_mm2":float(rdf.loc[rdf.region_state.eq("review"),"estimated_tissue_area_mm2"].sum()),
            "auto_exclude_tissue_area_mm2":float(rdf.loc[rdf.region_state.eq("auto_exclude"),"estimated_tissue_area_mm2"].sum()),
            "focus_median":medfocus,"focus_q01":q01,"focus_q05":q05,"focus_q10":float(np.nanquantile(tfocus,.10)) if len(tfocus) else np.nan,
            "focus_min":float(np.nanmin(tfocus)) if len(tfocus) else np.nan,
            "focus_candidate_fraction":float(rdf.loc[tissue_ix,"focus_candidate"].mean()) if n_tissue else np.nan,
            "stain_candidate_fraction":float(rdf.loc[tissue_ix,"stain_candidate"].mean()) if n_tissue else np.nan,
            **stripe}
        slide.close()
        return summary, rdf.to_dict("records"), {"sid":sid,"thumb":thumb,"rdf":rdf,"level":level,"rsize":rsize,
                                                    "mppx":mppx,"mppy":mppy}
    except Exception as e:
        if slide is not None:
            try: slide.close()
            except Exception: pass
        return {**base,"read_status":"error","read_error":repr(e),"traceback":traceback.format_exc(limit=2)}, [], None


def process_slide_payload(payload):
    row_dict, out_root, focus_threshold = payload
    return process_slide(SimpleNamespace(**row_dict), Path(out_root), focus_threshold)


def make_sample_sheet(sample_info, out_root: Path, seed: int):
    requests={"typical":[],"low-focus":[],"stain-or-fold":[]}
    for info in sample_info:
        if info is None: continue
        rdf=info["rdf"]
        tissue=rdf[rdf.region_state.ne("background")]
        if tissue.empty: continue
        good=tissue[~tissue.focus_candidate & ~tissue.stain_candidate]
        if len(good):
            median=float(good.focus_laplacian_var.median())
            r=good.iloc[(good.focus_laplacian_var-median).abs().argmin()]
            requests["typical"].append((info,r))
        if tissue.focus_candidate.any():
            requests["low-focus"].append((info,tissue[tissue.focus_candidate].sort_values("focus_laplacian_var").iloc[0]))
        if tissue.stain_candidate.any() or tissue.fold_or_dark_region_candidate.any():
            sub=tissue[tissue.stain_candidate | tissue.fold_or_dark_region_candidate]
            requests["stain-or-fold"].append((info,sub.iloc[0]))
    # Keep examples concise and reproducible: five examples/category, selected
    # from different WSIs when possible. Typical examples are random; anomaly
    # examples are the most extreme pilot candidates and are for manual review.
    rng=np.random.default_rng(seed)
    for cat in requests:
        vals=requests[cat]
        if cat=="typical" and len(vals)>5:
            ix=rng.choice(len(vals),5,replace=False); requests[cat]=[vals[i] for i in sorted(ix)]
        elif cat!="typical":
            requests[cat]=vals[:5]
    categories=list(requests)
    row_count=max((len(requests[k]) for k in categories),default=0)
    if not row_count: return
    cw,ch=520,315
    sheet=Image.new("RGB",(len(categories)*cw,row_count*ch),(250,250,250)); d=ImageDraw.Draw(sheet)
    color_map={"typical":(25,145,80),"low-focus":(245,150,0),"stain-or-fold":(150,65,180)}
    title_map={"typical":"Typical tissue (random)","low-focus":"Low-focus candidates","stain-or-fold":"Stain / fold candidates"}
    for c,cat in enumerate(categories):
        for k,(info,r) in enumerate(requests[cat]):
            slide=openslide.OpenSlide(str(info["raw_path"]))
            mppx,mppy=info["mppx"],info["mppy"]
            levmpp=mppx*np.asarray(slide.level_downsamples,float)
            hi_level=int(np.argmin(np.abs(levmpp-.5)))
            hi_mpp=float(levmpp[hi_level]); side=max(64,int(round(TILE_UM/hi_mpp)))
            x0=int(r.x0_um/mppx); y0=int(r.y0_um/mppy)
            raw=slide.read_region((x0,y0),hi_level,(side,side)).convert("RGB").resize((240,240),Image.Resampling.LANCZOS)
            slide.close()
            marked=raw.copy(); md=ImageDraw.Draw(marked)
            cc=color_map[cat]
            md.rectangle((1,1,238,238),outline=cc,width=6)
            md.rectangle((5,5,235,235),outline=(255,255,255),width=2)
            x=c*cw+10; y=k*ch+30
            sheet.paste(raw,(x,y)); sheet.paste(marked,(x+250,y))
            d.text((x,y-23),f"{title_map[cat]} | raw",fill=(20,20,20))
            d.text((x+250,y-23),"QC review mark",fill=cc)
            d.text((x,y+244),f"Sharpness={r.focus_laplacian_var:.1f}; tissue={r.tissue_fraction_thumb:.2f}",fill=(20,20,20))
            d.text((x,y+263),"Redacted slide-level identifiers",fill=(90,90,90))
    p=out_root/"private/representative_region_review.jpg"; p.parent.mkdir(parents=True,exist_ok=True)
    sheet.save(p,quality=92)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--source-root",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--phase",choices=["pilot","full"],required=True)
    ap.add_argument("--pilot-file",type=Path)
    ap.add_argument("--focus-threshold",type=float,default=None,
                    help="locked absolute Laplacian variance threshold after visual pilot review")
    ap.add_argument("--workers",type=int,default=1,
                    help="independent slide readers; source WSIs remain read-only")
    a=ap.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    manifest=pd.read_csv(a.source_root/"assembled/pilot_manifest.csv")
    if a.phase=="pilot":
        selected=choose_pilot(manifest,a.source_root)
        p=a.out/"private/pilot_selection.csv"; p.parent.mkdir(parents=True,exist_ok=True)
        selected.to_csv(p,index=False)
    else:
        if not a.pilot_file or not a.pilot_file.exists(): raise FileNotFoundError("full phase requires locked pilot slide list")
        selected=manifest[manifest.slide_id.astype(str).isin(pd.read_csv(a.pilot_file).slide_id.astype(str))]
    sums=[]; regions=[]; infos=[]
    if a.workers > 1 and len(selected) > 1:
        payloads=[(r._asdict(),str(a.out),a.focus_threshold) for r in selected.itertuples(index=False)]
        with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers) as pool:
            futures=[pool.submit(process_slide_payload,p) for p in payloads]
            for n,future in enumerate(concurrent.futures.as_completed(futures),1):
                summary,regs,info=future.result()
                sums.append(summary); regions.extend(regs)
                print(f"{a.phase}: processed {n}/{len(selected)}; status={summary['read_status']}; tissue_tiles={summary.get('tissue_tiles',0)}",flush=True)
    else:
        for r in selected.itertuples(index=False):
            summary,regs,info=process_slide(r,a.out,a.focus_threshold)
            sums.append(summary); regions.extend(regs)
            if info is not None and a.phase=="pilot":
                info["raw_path"]=str(r.raw_path); infos.append(info)
            print(f"{a.phase}: processed {len(sums)}/{len(selected)}; status={summary['read_status']}; tissue_tiles={summary.get('tissue_tiles',0)}",flush=True)
    d=a.out/"private"; d.mkdir(parents=True,exist_ok=True)
    config={"phase":a.phase,"source_root":str(a.source_root),"seed":SEED,"tile_um":TILE_UM,
            "target_mpp_um_px":TARGET_MPP,"overview_max_side_px":THUMB_MAX,
            "possible_mask":{"saturation_gt":5,"mean_rgb_lt":252,"or_mean_rgb_lt":230},
            "confident_mask":{"saturation_gt":12,"mean_rgb_lt":250,"or_mean_rgb_lt":185},
            "minimum_confident_coverage_for_focus_stain":0.20,"focus_review_robust_z_lte":-2.5,
            "stain_review_abs_robust_z_gte":4.5,"dark_pixels_alone_flag":False,
            "automatic_exclusion_focus_laplacian_below":a.focus_threshold,
            "automatic_exclusion_minimum_connected_tiles":3,"workers":a.workers}
    (d/f"run_config_{a.phase}.json").write_text(json.dumps(config,ensure_ascii=False,indent=2))
    pd.DataFrame(sums).to_csv(d/f"slide_quality_{a.phase}_private.csv",index=False)
    regdf=pd.DataFrame(regions)
    regdf.to_parquet(d/f"region_quality_{a.phase}_private.parquet",index=False)
    regdf.to_csv(d/f"region_quality_{a.phase}_private.csv.gz",index=False,compression="gzip")
    print(json.dumps({"phase":a.phase,"slides":len(sums),"read_ok":sum(x.get("read_status")=="ok" for x in sums),
                      "regions":len(regions),"out":str(a.out)},ensure_ascii=False))


if __name__=="__main__": main()
