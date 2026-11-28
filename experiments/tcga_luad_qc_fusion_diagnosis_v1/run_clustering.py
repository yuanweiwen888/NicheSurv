#!/usr/bin/env python3
"""Run patient-aware QC/fusion diagnosis on the existing TCGA-LUAD cohort."""
from __future__ import annotations

import argparse
import importlib.util
import itertools
import json
import os
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.neighbors import NearestNeighbors


METHODS = ["E1_concat_CVS", "E2_equal_graph_CSV", "E3_adaptive_graph_CSV",
           "E4_C_only", "E4_S_only", "E4_V_only", "E5_equal_graph_CS",
           "E5_equal_graph_CV", "E5_equal_graph_SV"]
TIERS = ["baseline", "loose", "moderate", "strict"]
TIER_MASKS = {"baseline": None, "loose": "keep_qc_loose", "moderate": "keep_qc_moderate", "strict": "keep_qc_strict"}
SEEDS_FULL = list(range(20261128, 20261138))
SEEDS_CV = [20261128, 20261129, 20261130, 20261131, 20261132]
K, RESOLUTION, PCA_SEED = 15, 2.0, 20261119


def load_base_module(path: Path):
    spec = importlib.util.spec_from_file_location("adaptive", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def get_medoid(reps: list[np.ndarray], seeds: list[int]):
    if len(reps) == 1:
        return 0
    scores = [np.mean([adjusted_rand_score(reps[i], reps[j]) for j in range(len(reps)) if i != j]) for i in range(len(reps))]
    return int(np.argmax(scores))


def cluster_summary(labels: np.ndarray, patients: np.ndarray, idx: pd.DataFrame,
                    quality: pd.DataFrame, method: str, tier: str, seed: int,
                    graph: sparse.csr_matrix):
    rows = []
    upper = sparse.triu(graph, k=1).tocoo()
    same = labels[upper.row] == labels[upper.col]
    weight = float(upper.data.sum())
    for lab in sorted(np.unique(labels)):
        ix = np.flatnonzero(labels == lab)
        sub = idx.iloc[ix]
        q = quality.iloc[ix]
        edge_sel = (labels[upper.row] == lab) & (labels[upper.col] == lab)
        touches = (labels[upper.row] == lab) | (labels[upper.col] == lab)
        own_patient_counts = sub.patient_id.value_counts()
        row = {
            "tier": tier, "method": method, "seed": int(seed), "niche_label": int(lab),
            "n_neighborhoods": int(len(ix)), "patient_coverage": int(sub.patient_id.nunique()),
            "median_neighborhoods_per_patient": float(own_patient_counts.median()),
            "min_neighborhoods_per_patient": int(own_patient_counts.min()),
            "median_cell_count": float(sub.cell_count_C.median()),
            "mean_log_density": float(sub.log1p_density.mean()),
            "median_center_focus": float(q.center_focus_laplacian_var_64.median()),
            "low_focus_fraction": float(q.flag_focus_low.mean()),
            "technical_flag_fraction": float(q.technical_flag_count_direct.gt(0).mean()),
            "low_spatial_support_fraction": float(q.flag_spatial_support_low.mean()),
            "low_cell_count_fraction": float(q.flag_low_cell_count_context_only.mean()),
            "within_cluster_edge_weight_fraction_global": float(upper.data[edge_sel].sum() / max(weight, 1e-12)),
            "within_cluster_edge_label_purity": float(upper.data[edge_sel].sum() / max(upper.data[touches].sum(), 1e-12)) if np.any(touches) else np.nan,
        }
        for t in ["Neoplastic", "Inflammatory", "Connective", "Dead", "Epithelial"]:
            denom = sub[[f"{x}_count" for x in ["Neoplastic", "Inflammatory", "Connective", "Dead", "Epithelial"]]].sum(axis=1).replace(0, np.nan)
            row[f"{t}_proportion_mean"] = float((sub[f"{t}_count"] / denom).mean())
        rows.append(row)
    return rows


def cross_patient_knn(x: np.ndarray, patients: np.ndarray, k=15):
    """Construct a diagnostic KNN graph after excluding same-patient neighbors."""
    n = len(x)
    counts = pd.Series(patients).value_counts()
    request = min(n, k + int(counts.max()))
    nn = NearestNeighbors(n_neighbors=request, metric="cosine", algorithm="brute", n_jobs=1).fit(x)
    dist, ind = nn.kneighbors(x)
    neigh = np.zeros((n, k), dtype=np.int32)
    dkeep = np.zeros((n, k), dtype=np.float64)
    for i in range(n):
        ok = [(float(d), int(j)) for d, j in zip(dist[i], ind[i]) if patients[j] != patients[i] and j != i]
        if len(ok) < k:
            raise ValueError(f"Cannot find {k} cross-patient neighbors for node {i}; got {len(ok)}")
        for pos, (d, j) in enumerate(ok[:k]):
            neigh[i, pos], dkeep[i, pos] = j, d
    scale = np.maximum(dkeep[:, -1], 1e-6)
    sim = np.exp(-(dkeep ** 2) / (scale[:, None] * scale[neigh] + 1e-12))
    mat = sparse.csr_matrix((sim.ravel(), (np.repeat(np.arange(n), k), neigh.ravel())), shape=(n, n))
    mat = mat.maximum(mat.T).tocsr()
    mat.setdiag(0); mat.eliminate_zeros()
    mat = mat / max(float(sparse.linalg.norm(mat)), 1e-12)
    return mat, neigh, dkeep


def image_review_crops(root: Path, out: Path, cohort: pd.DataFrame, qc: pd.DataFrame,
                       labels_by_tier: dict, keep_masks: dict, representative_rows: dict,
                       source_root: Path):
    """Save diverse, patient-disjoint H&E crops for visual QC and Niche 15 review."""
    import openslide
    from PIL import Image, ImageDraw
    img_dir = out / "representative_HnE"
    img_dir.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(source_root / "assembled/pilot_manifest.csv", usecols=["slide_id", "raw_path"])
    paths = dict(zip(manifest.slide_id.astype(str), manifest.raw_path.astype(str)))
    q = qc.set_index("neighborhood_id").loc[cohort.neighborhood_id.astype(str)].reset_index()
    # Review a broad sample: two patient-separated representatives for each
    # full-cohort E1/E2/E3 cluster and moderate-QC E1/E2/E3 cluster; plus the
    # most severe QC candidates and previous E3 Niche 15 examples.
    tasks = []
    for tier in ["baseline", "moderate"]:
        for method in ["E1_concat_CVS", "E2_equal_graph_CSV", "E3_adaptive_graph_CSV"]:
            lab = labels_by_tier[tier][method]
            for cl in sorted(np.unique(lab)):
                selected = representative_rows[tier][method].get(int(cl), [])
                for rep_i, rid in enumerate(selected, 1):
                    tasks.append((tier, method, int(cl), rep_i, rid, "representative"))

    # Add image-quality extremes and good-focus low-density examples, sampled
    # across patients. The sparse-tissue group is explicitly retained.
    candidates = [
        ("qc_review", "all", int(q.iloc[i].qc_rank) if "qc_rank" in q else i, i, "technical_candidate")
        for i in np.argsort(q.technical_flag_count_direct.to_numpy())[::-1][:24]
    ]
    low_density = q.flag_low_cell_count_context_only.to_numpy(bool) & ~q.flag_focus_low.to_numpy(bool)
    ld_ix = np.flatnonzero(low_density)
    if len(ld_ix):
        ld_ix = ld_ix[np.argsort(q.iloc[ld_ix].center_focus_laplacian_var_64.to_numpy(float))[::-1]][:16]
        candidates += [("qc_review", "all", int(i), int(i), "low_density_good_focus") for i in ld_ix]
    for _, method, _, local_i, tag in candidates:
        tasks.append(("qc_review", method, int(local_i), 1, int(local_i), tag))
    # Niche 15 is the label used in the previous E3 run.
    old15 = np.flatnonzero(labels_by_tier["baseline"]["E3_adaptive_graph_CSV"] == 15)
    if len(old15):
        rank = np.argsort(q.iloc[old15].center_focus_laplacian_var_64.to_numpy(float))
        for rep, pos in enumerate(rank[:12], 1):
            tasks.append(("previous_E3_Niche15", "E3_adaptive_graph_CSV", 15, rep, int(old15[pos]), "focus_low_to_high"))

    unique_tasks, seen = [], set()
    for task in tasks:
        if task[-2] not in seen:
            unique_tasks.append(task); seen.add(task[-2])
    by_slide = {}
    for task in unique_tasks:
        rid = task[4]
        row = cohort.iloc[rid]
        by_slide.setdefault(str(row.slide_id), []).append(task)
    output_rows = []
    palette = {1: (225, 49, 56, 210), 2: (37, 99, 191, 220), 3: (38, 160, 92, 220), 4: (100, 100, 100, 220), 5: (244, 136, 49, 220)}
    member_files = {p.name.split(".")[0]: p for p in (source_root / "assembled/members").glob("*.parquet")}
    for sid, ts in by_slide.items():
        slide = openslide.OpenSlide(paths[sid])
        memname = next((p for p in (source_root / "assembled/members").glob("*.parquet") if sid in p.name or p.name.startswith(sid)), None)
        members = pd.read_parquet(memname) if memname else pd.DataFrame()
        members["neighborhood_id"] = members.neighborhood_id.astype(str) if len(members) else []
        mgrp = {k: g for k, g in members.groupby("neighborhood_id", sort=False)} if len(members) else {}
        for tier, method, cl, rep_i, rid, tag in ts:
            row = cohort.iloc[rid]
            wid, hei = int(round(113 / row.mpp_x)), int(round(113 / row.mpp_y))
            x0, y0 = int(round(row.center_x_um / row.mpp_x - wid/2)), int(round(row.center_y_um / row.mpp_y - hei/2))
            im = slide.read_region((x0, y0), 0, (wid, hei)).convert("RGB")
            draw = ImageDraw.Draw(im, "RGBA")
            cells = mgrp.get(str(row.neighborhood_id), pd.DataFrame())
            radius = max(2, int(round(wid / 220)))
            for cell in cells.itertuples(index=False):
                px = int(round(wid/2 + (float(cell.x_um)-row.center_x_um)/row.mpp_x))
                py = int(round(hei/2 + (float(cell.y_um)-row.center_y_um)/row.mpp_y))
                if 0 <= px < wid and 0 <= py < hei:
                    co = palette.get(int(cell.cell_type), (255, 255, 255, 200))
                    draw.ellipse((px-radius, py-radius, px+radius, py+radius), fill=co)
            bar_px = max(1, int(round(100.0 / float(row.mpp_x))))
            bx, by = 12, hei - 20
            draw.line((bx, by, bx + bar_px, by), fill=(255, 255, 255, 255), width=6)
            draw.line((bx, by, bx + bar_px, by), fill=(20, 20, 20, 255), width=2)
            draw.text((bx, by - 18), "100 um", fill=(255, 255, 255, 255), stroke_width=2, stroke_fill=(20, 20, 20, 255))
            fn = f"{tier}_{method}_cluster{cl:02d}_rep{rep_i}_{row.neighborhood_id}.jpg"
            im.save(img_dir / fn, quality=92)
            qrow = q.iloc[rid]
            output_rows.append({"file": fn, "tier": tier, "method": method, "cluster": cl,
                                "neighborhood_id": row.neighborhood_id, "patient_id": row.patient_id,
                                "slide_id": sid, "review_reason": tag,
                                "cell_count": int(row.cell_count_C),
                                "log_density": float(row.log1p_density),
                                "center_focus": float(qrow.center_focus_laplacian_var_64),
                                "technical_flags": int(qrow.technical_flag_count_direct),
                                "tissue_fraction": float(qrow.image_tissue_fraction)})
        slide.close()
    pd.DataFrame(output_rows).to_csv(out / "tables/representative_HnE_index_private.csv", index=False)
    # Contact sheets are split by task type so visual review stays readable.
    all_items = output_rows
    for group in ["baseline", "moderate", "qc_review", "previous_E3_Niche15"]:
        items = [r for r in all_items if r["tier"] == group]
        if not items: continue
        ncol, thumbw, thumbh = 5, 250, 250
        canvas = Image.new("RGB", (ncol*thumbw, ((len(items)+ncol-1)//ncol)*(thumbh+48)), "white")
        dr = ImageDraw.Draw(canvas)
        for j, meta in enumerate(items):
            im = Image.open(img_dir / meta["file"]); im.thumbnail((thumbw-8, thumbh-8))
            x, y = (j % ncol)*thumbw, (j//ncol)*(thumbh+48)
            canvas.paste(im, (x+(thumbw-im.width)//2, y+(thumbh-im.height)//2))
            dr.text((x+6, y+thumbh+1), f"{meta['method']} C{meta['cluster']} | n={meta['cell_count']}", fill="black")
            dr.text((x+6, y+thumbh+20), f"focus={meta['center_focus']:.1f} flags={meta['technical_flags']}", fill="black")
        canvas.save(img_dir / f"contact_sheet_{group}.jpg", quality=90)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-root", required=True, type=Path)
    ap.add_argument("--previous-out", required=True, type=Path)
    ap.add_argument("--qc-dir", required=True, type=Path)
    ap.add_argument("--folds", required=True, type=Path)
    ap.add_argument("--script", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--skip-cv", action="store_true")
    ap.add_argument("--skip-images", action="store_true")
    a = ap.parse_args()
    start = time.time()
    out = a.out
    for folder in ["tables", "figures", "logs"]: (out / folder).mkdir(parents=True, exist_ok=True)
    mod = load_base_module(a.script)
    old = pd.read_parquet(a.previous_out / "tables/full_sample_medoid_labels_private.parquet",
                          columns=["neighborhood_id", "old_niche_label"])
    old = old.rename(columns={"old_niche_label": "niche_label"})
    tmp_labels = out / "baseline_labels_for_alignment_private.parquet"
    old.to_parquet(tmp_labels, index=False)
    base, v113, folds, integrity = mod.load_cohort(a.source_root, tmp_labels, a.folds)
    quality = pd.read_parquet(a.qc_dir / "neighborhood_qc_metrics_private.parquet")
    quality = quality.set_index("neighborhood_id").loc[base.neighborhood_id.astype(str)].reset_index()
    if not np.array_equal(quality.neighborhood_id.astype(str).to_numpy(), base.neighborhood_id.astype(str).to_numpy()):
        raise ValueError("QC rows do not align exactly to base cohort")
    # Freeze the predeclared QC rules here as well as in extract_qc.py so an
    # interrupted extraction can be resumed without rescanning the WSI files.
    quality["flag_focus_low"] = (quality.image_focus_laplacian_var_128.lt(25)
                                 | quality.image_focus_robust_z.le(-2.576)
                                 | quality.center_focus_robust_z.le(-2.576))
    quality["flag_focus_borderline"] = quality.center_focus_robust_z.le(-1.645)
    quality["flag_fold_candidate"] = (quality.tissue_dark_fraction_lt80.gt(.55)
                                      & quality.very_dark_pixel_fraction_lt35.gt(.15))
    quality["flag_dark_fold_or_stain"] = quality.flag_fold_candidate | quality.flag_stain_extreme
    quality["technical_flag_count_direct"] = quality[["flag_focus_low", "flag_tissue_sparse_in_crop",
        "flag_stain_extreme", "flag_fold_candidate", "flag_cell_confidence_low"]].sum(axis=1)
    quality["keep_qc_loose"] = quality.technical_flag_count_direct.lt(2)
    quality["keep_qc_moderate"] = quality.technical_flag_count_direct.eq(0)
    quality["keep_qc_strict"] = quality.technical_flag_count_direct.eq(0) & ~(quality.flag_spatial_support_low & quality.flag_focus_borderline)
    quality["qc_category"] = np.select(
        [quality.technical_flag_count_direct.ge(2), quality.technical_flag_count_direct.eq(1), quality.flag_spatial_support_low],
        ["multiple_technical_flags", "single_technical_flag", "spatial_support_low_only"], default="no_flag")
    quality.to_parquet(a.qc_dir / "neighborhood_qc_metrics_private.parquet", index=False)
    quality.to_csv(a.qc_dir / "neighborhood_qc_metrics_private.csv.gz", index=False, compression="gzip")
    base = base.reset_index(drop=True)
    base["cell_count_C"] = base[[f"{t}_count" for t in ["Neoplastic", "Inflammatory", "Connective", "Dead", "Epithelial"]]].sum(axis=1)
    # Track original E3 labels (the previous run's saved medoid table).
    prevlabels = pd.read_parquet(a.previous_out / "tables/full_sample_medoid_labels_private.parquet")
    prevlabels = prevlabels.set_index("neighborhood_id").loc[base.neighborhood_id.astype(str)].reset_index()
    old_e3 = prevlabels.E3_adaptive_graph_CSV.to_numpy(np.int32)

    rows = []
    kept_masks = {"baseline": np.ones(len(base), dtype=bool)}
    for tier, col in TIER_MASKS.items():
        if col:
            kept_masks[tier] = quality[col].fillna(False).to_numpy(bool)
        m = kept_masks[tier]
        patients = base.patient_id.astype(str).to_numpy()
        per_patient = pd.DataFrame({"patient_id": patients, "keep": m}).groupby("patient_id").agg(n_total=("keep", "size"), n_kept=("keep", "sum"))
        rows.append({"tier": tier, "n_input": int(len(m)), "n_kept": int(m.sum()), "n_removed": int((~m).sum()),
                     "retention_fraction": float(m.mean()), "n_patients_retained": int(np.sum(per_patient.n_kept > 0)),
                     "patient_loss_fraction_median": float((1-per_patient.n_kept/per_patient.n_total).median()),
                     "patient_loss_fraction_p90": float((1-per_patient.n_kept/per_patient.n_total).quantile(.9)),
                     "patient_loss_fraction_max": float((1-per_patient.n_kept/per_patient.n_total).max()),
                     "n_patients_with_zero_rows": int(np.sum(per_patient.n_kept == 0)),
                     "removed_low_cell_count_fraction": float(quality.loc[~m, "flag_low_cell_count_context_only"].mean()) if (~m).any() else 0.0,
                     "removed_median_cell_count": float(base.loc[~m, "cell_count_C"].median()) if (~m).any() else np.nan,
                     "removed_median_center_focus": float(quality.loc[~m, "center_focus_laplacian_var_64"].median()) if (~m).any() else np.nan,
                     "removed_mean_direct_flags": float(quality.loc[~m, "technical_flag_count_direct"].mean()) if (~m).any() else 0.0})
    pd.DataFrame(rows).to_csv(out / "tables/qc_retention_patient_loss.csv", index=False)
    patient_loss = pd.DataFrame(index=sorted(set(patients)))
    patient_loss.index.name = "patient_id"
    for tier in TIERS:
        patient_loss[tier] = pd.Series(1-kept_masks[tier].astype(float)).groupby(pd.Series(patients, name="patient_id")).mean()
    patient_loss.reset_index().to_csv(out / "tables/qc_patient_loss_private.csv", index=False)
    # QC feature distributions and removal vs retention summaries.
    feature_cols = ["image_tissue_fraction", "image_focus_laplacian_var_128", "center_focus_laplacian_var_64",
                    "mean_saturation_rgb_range", "mean_brightness_0_255", "dark_pixel_fraction_lt60",
                    "hed_hematoxylin_median", "hed_eosin_median", "member_confidence_mean", "center_confidence",
                    "cell_count_C", "edge_count", "spatial_type_pair_support_n", "technical_flag_count_direct"]
    dist_rows = []
    for tier in TIERS:
        mask = kept_masks[tier]
        for status, subset in [("retained", mask), ("removed", ~mask)]:
            if not subset.any(): continue
            for col in feature_cols:
                vals = quality[col].to_numpy(float) if col in quality else base[col].to_numpy(float)
                z = vals[subset]
                dist_rows.append({"tier": tier, "status": status, "feature": col,
                                  "n": int(np.isfinite(z).sum()), "mean": float(np.nanmean(z)),
                                  "median": float(np.nanmedian(z)), "p10": float(np.nanquantile(z,.1)),
                                  "p90": float(np.nanquantile(z,.9))})
    pd.DataFrame(dist_rows).to_csv(out / "tables/qc_feature_retained_removed.csv", index=False)

    all_metrics, stability_rows, all_labels = [], [], {}
    graph_diag_rows, overlap_rows, graph_sim_rows, weight_rows = [], [], [], []
    knn_dist_rows, edge_weight_rows = [], []
    cluster_rows, method_agreement_rows, common_rows, view_support_rows = [], [], [], []
    representative_rows = {}
    cv_metrics_rows, cv_stab_rows, cv_weight_rows, cv_graph_rows = [], [], [], []
    baseline_labels, baseline_medoid_seeds, medoid_seeds_by_tier = {}, {}, {}
    raw_all = mod.raw_modality_blocks(base, v113)
    for tier in TIERS:
        mask = kept_masks[tier]
        sub = base.loc[mask].reset_index(drop=True)
        qsub = quality.loc[mask].reset_index(drop=True)
        pats = sub.patient_id.astype(str).to_numpy()
        raw = {v: raw_all[v][mask] for v in ["C", "S", "V"]}
        transformed, preproc, _ = mod.fit_transform_views(raw, np.arange(len(sub)), np.arange(len(sub)), PCA_SEED)
        blocks = {v: transformed[v][0] for v in ["C", "S", "V"]}
        result = mod.make_full_suite(blocks, pats, K, RESOLUTION, SEEDS_FULL)
        (graphs, weights, trace, labels_long, metrics, pairstab, labels_matrix,
         diagnostics, cache) = result
        medoid_seeds_by_tier[tier] = {}
        if tier == "baseline":
            baseline_labels = {m: labels_matrix[m][get_medoid(labels_matrix[m], SEEDS_FULL)] for m in METHODS}
            baseline_medoid_seeds = {m: SEEDS_FULL[get_medoid(labels_matrix[m], SEEDS_FULL)] for m in METHODS}
        all_labels[tier] = {}
        label_by_method = {}
        representative_rows[tier] = {}
        for method in METHODS:
            reps = labels_matrix[method]
            medoid_i = get_medoid(reps, SEEDS_FULL)
            medoid_seed = SEEDS_FULL[medoid_i]
            medoid_seeds_by_tier[tier][method] = medoid_seed
            medoid_lab = reps[medoid_i]
            label_by_method[method] = medoid_lab
            all_labels[tier][method] = medoid_lab
            if method in ["E1_concat_CVS", "E2_equal_graph_CSV", "E3_adaptive_graph_CSV"]:
                representative_rows[tier][method] = {}
                global_rows = np.flatnonzero(mask)
                mat = graphs[method]
                for lab in sorted(np.unique(medoid_lab)):
                    local_ix = np.flatnonzero(medoid_lab == lab)
                    subg = mat[local_ix][:, local_ix]
                    deg = np.asarray(subg.sum(axis=1)).ravel()
                    order = np.argsort(deg)[::-1]
                    chosen, seen_patient = [], set()
                    for pos in order:
                        row_ix = int(global_rows[local_ix[pos]])
                        pat = str(base.iloc[row_ix].patient_id)
                        if pat not in seen_patient:
                            chosen.append(row_ix); seen_patient.add(pat)
                        if len(chosen) >= 2: break
                    representative_rows[tier][method][int(lab)] = chosen
            dfx = metrics.loc[metrics.method.eq(method)].copy(); dfx["tier"] = tier
            all_metrics.extend(dfx.to_dict("records"))
            pfx = pairstab.loc[pairstab.method.eq(method)].copy(); pfx["tier"] = tier
            stability_rows.extend(pfx.to_dict("records"))
            cluster_rows.extend(cluster_summary(medoid_lab, pats, sub, qsub, method, tier, medoid_seed, graphs[method] if method in graphs else result[0][method]))
        # Keep each tier's medoid labels with original row IDs.
        labdf = pd.DataFrame({"neighborhood_id": sub.neighborhood_id.astype(str), "patient_id": pats,
                              **{m: label_by_method[m] for m in METHODS}})
        labdf.to_parquet(out / f"tables/{tier}_medoid_labels_private.parquet", index=False)
        # Method agreement within tier, plus old-to-new niche correspondence.
        for ma, mb in itertools.combinations(METHODS, 2):
            method_agreement_rows.append({"tier": tier, "method_a": ma, "method_b": mb,
                                           "ARI": float(adjusted_rand_score(label_by_method[ma], label_by_method[mb])),
                                           "NMI": float(normalized_mutual_info_score(label_by_method[ma], label_by_method[mb]))})
        if tier != "baseline":
            original_ix = np.flatnonzero(mask)
            for method in METHODS:
                base_on_kept = baseline_labels[method][original_ix]
                new_lab = label_by_method[method]
                common_rows.append({"tier": tier, "method": method, "n_common_neighborhoods": int(mask.sum()),
                                    "baseline_medoid_seed": int(baseline_medoid_seeds[method]),
                                    "qc_medoid_seed": int(medoid_seeds_by_tier[tier][method]),
                                    "ARI_baseline_vs_QC_on_common_rows": float(adjusted_rand_score(base_on_kept, new_lab)),
                                    "NMI_baseline_vs_QC_on_common_rows": float(normalized_mutual_info_score(base_on_kept, new_lab))})
        trace["tier"] = tier
        if len(trace): weight_rows.extend(trace.to_dict("records"))
        # Graph diagnostics from each view, KNN overlap and calibrated-graph
        # similarity are recomputed on the identical condition-specific rows.
        gbase, nbs, dists, scales = cache[:4]
        for v in ["C", "S", "V"]:
            diag = mod.graph_diagnostics(v, gbase[v], nbs[v], dists[v], pats)
            graph_diag_rows.append({"tier": tier, "diag_type": "view_graph", **diag})
            dv = np.asarray(dists[v]).ravel()
            knn_dist_rows.extend({"tier": tier, "view": v, "knn_cosine_distance": float(x)} for x in dv)
            ev = sparse.triu(gbase[v], k=1).data
            edge_weight_rows.append({"tier": tier, "graph": v, "n_undirected_edges": int(len(ev)),
                                     **{f"weight_{q}": float(np.quantile(ev, q)) for q in [0,.1,.25,.5,.75,.9,.99,1]},
                                     "weight_mean": float(ev.mean()), "weight_sd": float(ev.std())})
        ov = mod.neighbor_overlap({v: nbs[v] for v in ["C", "S", "V"]})
        for r in ov.to_dict("records"): overlap_rows.append({"tier": tier, **r})
        for va, vb in itertools.combinations(["C", "S", "V"], 2):
            ga, gb = gbase[va], gbase[vb]
            cos = float(ga.multiply(gb).sum() / max(1e-12, sparse.linalg.norm(ga)*sparse.linalg.norm(gb)))
            ea = set(zip(*sparse.triu(ga, k=1).nonzero()))
            eb = set(zip(*sparse.triu(gb, k=1).nonzero()))
            graph_sim_rows.append({"tier": tier, "view_a": va, "view_b": vb,
                                   "frobenius_similarity": cos,
                                   "edge_set_jaccard": len(ea & eb)/max(1, len(ea | eb))})
        for method in ["E1_concat_CVS", "E2_equal_graph_CSV", "E3_adaptive_graph_CSV"]:
            labs = label_by_method[method]
            ev = sparse.triu(graphs[method], k=1).data
            edge_weight_rows.append({"tier": tier, "graph": method, "n_undirected_edges": int(len(ev)),
                                     **{f"weight_{q}": float(np.quantile(ev, q)) for q in [0,.1,.25,.5,.75,.9,.99,1]},
                                     "weight_mean": float(ev.mean()), "weight_sd": float(ev.std())})
            for view in ["C", "S", "V"]:
                upper = sparse.triu(gbase[view], k=1).tocoo()
                same_lab = labs[upper.row] == labs[upper.col]
                total_w = float(upper.data.sum())
                view_support_rows.append({"tier": tier, "method_partition": method, "view_graph": view,
                                          "same_niche_edge_fraction": float(same_lab.mean()) if len(same_lab) else np.nan,
                                          "same_niche_edge_weight_fraction": float(upper.data[same_lab].sum()/max(total_w,1e-12)),
                                          "same_patient_edge_fraction": float(np.mean(pats[upper.row] == pats[upper.col])) if len(upper.data) else np.nan,
                                          "n_view_graph_edges": int(len(upper.data))})
        # Cross-patient visual graph is a mechanistic diagnostic, never treated
        # as the preferred clinical model by construction.
        vxp, xp_neigh, xp_dist = cross_patient_knn(blocks["V"], pats, K)
        xplabs, xpmetrics, xpair, _ = [], [], [], []
        for seed in SEEDS_FULL:
            lab, ncl, quality_score = mod.leiden(vxp, RESOLUTION, seed)
            xplabs.append(lab)
            vc = pd.Series(lab).value_counts()
            cov = pd.DataFrame({"label": lab, "patient": pats}).groupby("label").patient.nunique()
            xpmetrics.append({"tier": tier, "method": "E4_V_cross_patient_knn", "seed": int(seed), "n_clusters": ncl,
                              "min_cluster_size": int(vc.min()), "patient_coverage_min": int(cov.min()),
                              "patient_coverage_median": float(cov.median()), "leiden_quality": quality_score})
        for i, j in itertools.combinations(range(len(xplabs)), 2):
            xpair.append(adjusted_rand_score(xplabs[i], xplabs[j]))
        xpmed = get_medoid(xplabs, SEEDS_FULL)
        all_metrics.extend(xpmetrics)
        all_metrics.append({"tier": tier, "method": "E4_V_cross_patient_knn", "seed": -1,
                            "n_clusters": int(len(np.unique(xplabs[xpmed]))),
                            "medoid_seed": int(SEEDS_FULL[xpmed]),
                            "cross_seed_ARI_median": float(np.median(xpair)),
                            "cross_seed_NMI_median": float(np.median([normalized_mutual_info_score(xplabs[i], xplabs[j]) for i,j in itertools.combinations(range(len(xplabs)),2)]))})
        all_labels[tier]["E4_V_cross_patient_knn"] = xplabs[xpmed]
        pd.DataFrame({"neighborhood_id": sub.neighborhood_id.astype(str), "patient_id": pats,
                      "label": xplabs[xpmed]}).to_parquet(out / f"tables/{tier}_cross_patient_V_labels_private.parquet", index=False)
        # Diagnostic edge metrics from V and cross-patient V.
        original_v_same = graph_diag_rows[-1] if False else None
        xpupper = sparse.triu(vxp, k=1).tocoo()
        graph_diag_rows.append({"tier": tier, "diag_type": "cross_patient_V", "view": "V_cross_patient",
                                "n_nodes": len(pats), "k": K, "undirected_edges": int(xpupper.nnz),
                                "same_patient_edge_fraction": float(np.mean(pats[xpupper.row] == pats[xpupper.col])) if xpupper.nnz else np.nan,
                                "mean_knn_distance": float(xp_dist.mean()), "median_knn_distance": float(np.median(xp_dist)),
                                "p90_knn_distance": float(np.quantile(xp_dist,.9))})
        # Matched old-to-new Niche correspondence for E1/E2/E3.
        for method in ["E1_concat_CVS", "E2_equal_graph_CSV", "E3_adaptive_graph_CSV"]:
            old_subset = old_e3[mask]
            ct = pd.crosstab(pd.Series(old_subset, name="previous_E3_label"), pd.Series(label_by_method[method], name="current_label"))
            ct.stack().rename("n_neighborhoods").reset_index().assign(tier=tier, method=method).to_csv(
                out / f"tables/correspondence_{tier}_{method}.csv", index=False)

        # Patient-held-out analysis: all fitting (RobustScaler, PCA, graph,
        # adaptive weights) is restricted to training patients within each fold.
        if not a.skip_cv:
            for fold in folds:
                trp, vap = set(map(str, fold["train_patients"])), set(map(str, fold["validation_patients"]))
                tr_idx = np.flatnonzero(mask & base.patient_id.astype(str).isin(trp).to_numpy())
                va_idx = np.flatnonzero(mask & base.patient_id.astype(str).isin(vap).to_numpy())
                if not len(tr_idx) or not len(va_idx):
                    raise ValueError(f"Empty train/validation after QC tier={tier}, fold={fold['fold']}")
                raw_fold = raw_all
                zblocks, _, _ = mod.fit_transform_views(raw_fold, tr_idx, va_idx, PCA_SEED)
                fold_result = mod.run_method_suite(
                    {v: zblocks[v][0] for v in ["C", "S", "V"]},
                    {v: zblocks[v][1] for v in ["C", "S", "V"]},
                    base.iloc[tr_idx].patient_id.astype(str).to_numpy(),
                    base.iloc[va_idx].patient_id.astype(str).to_numpy(), K, RESOLUTION, SEEDS_CV, int(fold["fold"]))
                cmetrics, cstab, _, _, _, ctraces, cweights, _, cdiag, _ = fold_result
                cmetrics["tier"] = tier; cmetrics["train_kept_n"] = len(tr_idx); cmetrics["validation_kept_n"] = len(va_idx)
                cv_metrics_rows.extend(cmetrics.to_dict("records"))
                cstab["tier"] = tier; cv_stab_rows.extend(cstab.to_dict("records"))
                for tr in ctraces:
                    tr["tier"] = tier; tr["fold"] = int(fold["fold"])
                    cv_weight_rows.extend(tr.to_dict("records"))
                for dg in cdiag:
                    cv_graph_rows.append({"tier": tier, "fold": int(fold["fold"]), **dg})
                print(f"finished CV tier={tier} fold={fold['fold']}", flush=True)
        print(f"finished full cohort tier={tier} n={len(sub)}", flush=True)

    # Save diagnostic tables.
    pd.DataFrame(all_metrics).to_csv(out / "tables/full_cluster_metrics_all_seeds.csv", index=False)
    pd.DataFrame(stability_rows).to_csv(out / "tables/full_seed_pairwise_stability.csv", index=False)
    pd.DataFrame(graph_diag_rows).to_csv(out / "tables/graph_diagnostics.csv", index=False)
    pd.DataFrame(knn_dist_rows).to_csv(out / "tables/knn_distance_values.csv.gz", index=False, compression="gzip")
    pd.DataFrame(edge_weight_rows).to_csv(out / "tables/graph_edge_weight_distribution.csv", index=False)
    pd.DataFrame(overlap_rows).to_csv(out / "tables/knn_neighbor_overlap.csv", index=False)
    pd.DataFrame(graph_sim_rows).to_csv(out / "tables/graph_similarity.csv", index=False)
    pd.DataFrame(weight_rows).to_csv(out / "tables/adaptive_weight_trace.csv", index=False)
    pd.DataFrame(cluster_rows).to_csv(out / "tables/cluster_profiles_patient_coverage.csv", index=False)
    pd.DataFrame(method_agreement_rows).to_csv(out / "tables/method_agreement.csv", index=False)
    pd.DataFrame(common_rows).to_csv(out / "tables/qc_common_row_ARI_NMI.csv", index=False)
    pd.DataFrame(view_support_rows).to_csv(out / "tables/modality_support_for_niches.csv", index=False)
    if cv_metrics_rows:
        pd.DataFrame(cv_metrics_rows).to_csv(out / "tables/cv_patient_out_metrics.csv", index=False)
        pd.DataFrame(cv_stab_rows).to_csv(out / "tables/cv_seed_stability.csv", index=False)
        pd.DataFrame(cv_weight_rows).to_csv(out / "tables/cv_adaptive_weight_trace.csv", index=False)
        pd.DataFrame(cv_graph_rows).to_csv(out / "tables/cv_graph_diagnostics.csv", index=False)

    # Previous E3 Niche 15 issue: same old label, split by QC flags and image quality.
    n15 = old_e3 == 15
    niche15_rows = []
    for label, mask in [("previous_E3_Niche15", n15), ("other_previous_E3", ~n15)]:
        for qc_status, condition in [("all", np.ones(len(base), dtype=bool)), ("removed_moderate", ~kept_masks["moderate"]),
                                     ("retained_moderate", kept_masks["moderate"]), ("removed_strict", ~kept_masks["strict"])]:
            mm = mask & condition
            if mm.any():
                niche15_rows.append({"group": label, "qc_status": qc_status, "n": int(mm.sum()),
                                     "median_cell_count": float(base.loc[mm,"cell_count_C"].median()),
                                     "median_focus": float(quality.loc[mm,"center_focus_laplacian_var_64"].median()),
                                     "low_focus_fraction": float(quality.loc[mm,"flag_focus_low"].mean()),
                                     "mean_direct_flags": float(quality.loc[mm,"technical_flag_count_direct"].mean()),
                                     "median_confidence": float(quality.loc[mm,"member_confidence_mean"].median()),
                                     "patient_coverage": int(base.loc[mm,"patient_id"].nunique()),
                                     "mean_tissue_fraction": float(quality.loc[mm,"image_tissue_fraction"].mean())})
    pd.DataFrame(niche15_rows).to_csv(out / "tables/previous_E3_Niche15_review.csv", index=False)

    if not a.skip_images:
        image_review_crops(a.source_root, out, base, quality, all_labels, kept_masks, representative_rows, a.source_root)

    # Figures from the actual run.
    figdir = out / "figures"
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    qret = pd.DataFrame(rows)
    fig, ax = plt.subplots(1, 2, figsize=(10,4))
    ax[0].bar(qret.tier, qret.n_kept, color=["#476f91","#6c9f85","#d9a441","#c76a55"])
    ax[0].set_ylabel("Neighborhoods retained"); ax[0].set_title("QC tier retention")
    ax[1].bar(qret.tier, 100*qret.patient_loss_fraction_median, color="#6c8397", label="median")
    ax[1].scatter(qret.tier, 100*qret.patient_loss_fraction_max, color="#bd4b4b", label="maximum", zorder=3)
    ax[1].set_ylabel("Neighborhoods removed per patient (%)"); ax[1].legend(frameon=False); ax[1].set_title("Patient-level loss")
    fig.tight_layout(); fig.savefig(figdir / "01_qc_retention.png", dpi=180); plt.close(fig)

    met = pd.DataFrame(all_metrics)
    sub = met.loc[met.seed.eq(-1) & met.method.isin(METHODS)]
    fig, ax = plt.subplots(1, 2, figsize=(12,4.5))
    for i, metric in enumerate(["cross_seed_ARI_median", "cross_seed_NMI_median"]):
        pivot = sub.pivot(index="method", columns="tier", values=metric).reindex(index=METHODS, columns=TIERS)
        pivot.plot(kind="bar", ax=ax[i], color=["#476f91","#6c9f85","#d9a441","#c76a55"])
        ax[i].set_title(metric.replace("_", " ")); ax[i].set_ylabel("Seed agreement"); ax[i].set_xlabel("")
        ax[i].tick_params(axis="x", rotation=55); ax[i].legend(title="QC")
    fig.tight_layout(); fig.savefig(figdir / "02_seed_stability_by_method_qc.png", dpi=180); plt.close(fig)

    ovdf = pd.DataFrame(overlap_rows)
    fig, ax = plt.subplots(figsize=(9,4.5))
    for pair, g in ovdf.groupby(ovdf.view_a+"–"+ovdf.view_b):
        ax.plot(g.tier, g.mean_per_neighborhood_jaccard, marker="o", label=pair)
    ax.set(ylabel="Mean neighborhood Jaccard", title="C/S/V nearest-neighbor overlap"); ax.legend(frameon=False, ncol=3)
    fig.tight_layout(); fig.savefig(figdir / "03_neighbor_overlap_qc.png", dpi=180); plt.close(fig)

    trace = pd.DataFrame(weight_rows)
    if len(trace):
        summaryw = trace.groupby("tier")[["weight_C","weight_S","weight_V"]].last().reindex(TIERS)
        fig, ax = plt.subplots(figsize=(7,4))
        for v in ["C","S","V"]: ax.plot(summaryw.index, summaryw[f"weight_{v}"], marker="o", label=v)
        ax.set(ylim=(0,1), ylabel="Adaptive weight", title="Final adaptive weights by QC tier"); ax.legend(frameon=False)
        fig.tight_layout(); fig.savefig(figdir / "04_adaptive_weights_qc.png", dpi=180); plt.close(fig)

    stab = pd.DataFrame(stability_rows)
    fig, ax = plt.subplots(figsize=(10,4.8))
    vals, labels = [], []
    for method in ["E1_concat_CVS","E2_equal_graph_CSV","E3_adaptive_graph_CSV"]:
        for tier in TIERS:
            z = stab.loc[stab.method.eq(method)&stab.tier.eq(tier),"ARI"].dropna().to_numpy()
            vals.append(z); labels.append(f"{method.split('_')[0]}\n{tier}")
    ax.boxplot(vals, showfliers=False); ax.set_xticks(range(1,len(labels)+1),labels)
    ax.set_ylabel("Pairwise seed ARI"); ax.set_title("E1/E2/E3 stability across QC tiers")
    fig.tight_layout(); fig.savefig(figdir / "05_primary_stability_distributions.png", dpi=180); plt.close(fig)

    # Per-tier graph structure and patient-specificity.
    gd = pd.DataFrame(graph_diag_rows)
    gdv = gd.loc[gd.view.isin(["C","S","V","V_cross_patient"]) & gd.same_patient_edge_fraction.notna()]
    fig, ax = plt.subplots(figsize=(8,4))
    for v,g in gdv.groupby("view"):
        if "tier" in g: ax.plot(g.tier, g.same_patient_edge_fraction, marker="o", label=v)
    ax.set(ylim=(0,1), ylabel="Same-patient edge fraction", title="Patient-specificity of modality graphs"); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(figdir / "06_same_patient_graph_edges.png", dpi=180); plt.close(fig)

    cfg = {"n_baseline": int(len(base)), "n_patients": int(base.patient_id.nunique()), "n_slides": int(base.slide_id.nunique()),
           "k": K, "leiden_resolution": RESOLUTION, "pca_seed": PCA_SEED, "full_seeds": SEEDS_FULL, "cv_seeds": SEEDS_CV,
           "patient_folds": str(a.folds), "QC_tiers": {"loose":"keep all except >=2 direct technical flags",
               "moderate":"keep only rows with no direct technical flags",
               "strict":"moderate plus exclude low spatial support only when focus is borderline"},
           "low_cell_count_handling":"context flag only; never excluded by cell count alone",
           "full_sample_interpretation":"descriptive; train-only preprocessing and patient-out CV results reported separately",
           "cluster_method_suite": METHODS, "no_rna_or_survival_used": True,
           "elapsed_seconds": round(time.time()-start,1), "input_integrity": integrity}
    (out / "run_config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False))
    print("completed", out, "elapsed_seconds", round(time.time()-start,1), flush=True)


if __name__ == "__main__":
    main()
