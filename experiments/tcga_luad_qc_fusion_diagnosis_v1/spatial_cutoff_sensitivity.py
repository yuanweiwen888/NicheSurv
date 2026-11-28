#!/usr/bin/env python3
"""Assess spatial-statistic stability to a predeclared ±5 um adjacency cutoff."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

TYPES = ["Neoplastic", "Inflammatory", "Connective", "Dead", "Epithelial"]
PAIRS = [(i,j) for i in range(5) for j in range(i,5)]
PAIR_NAMES = [f"{TYPES[i]}__{TYPES[j]}" for i,j in PAIRS]
LOOKUP = np.zeros((5,5), dtype=np.int16)
for p,(i,j) in enumerate(PAIRS): LOOKUP[i,j]=LOOKUP[j,i]=p
CUTOFFS = [25.0,30.0,35.0]

def spatial_summary(g):
    labels = g.cell_type.to_numpy(np.int16)-1
    xy = g[["x_um","y_um"]].to_numpy(float)
    valid = np.isin(labels, np.arange(5)) & np.isfinite(xy).all(axis=1)
    labels,xy=labels[valid],xy[valid]
    row={"n_cells":int(len(labels))}
    for cutoff in CUTOFFS:
        edges=np.asarray(list(cKDTree(xy).query_pairs(cutoff)),dtype=np.int32)
        if edges.size:
            codes=LOOKUP[labels[edges[:,0]],labels[edges[:,1]]]
            counts=np.bincount(codes,minlength=len(PAIRS)).astype(float)
            frac=counts/counts.sum()
            nz=frac>0
            entropy=float(-np.sum(frac[nz]*np.log(frac[nz])))
        else:
            counts=np.zeros(len(PAIRS)); frac=np.full(len(PAIRS),np.nan); entropy=np.nan
        row[f"edge_count_{int(cutoff)}um"]=int(counts.sum())
        row[f"pair_entropy_{int(cutoff)}um"]=entropy
        row[f"supported_pair_count_{int(cutoff)}um"]=int(np.sum(counts>0))
        for name,x in zip(PAIR_NAMES,frac): row[f"adj_{name}_fraction_{int(cutoff)}um"]=x
    return row

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--source-root',required=True,type=Path)
    ap.add_argument('--out',required=True,type=Path)
    a=ap.parse_args()
    out=a.out; (out/'tables').mkdir(parents=True,exist_ok=True)
    qc=pd.read_parquet(out/'neighborhood_qc_metrics_private.parquet',columns=['neighborhood_id','patient_id','cell_count_C'])
    base=qc.rename(columns={'cell_count_C':'cell_count'}).copy()
    s=pd.read_parquet(a.source_root/'optimized/S_optimized.parquet')
    s=s.loc[s.neighborhood_radius_um.eq(100),['neighborhood_id',*[f'adj_{p}_fraction' for p in PAIR_NAMES]]]
    base=base.merge(s,on='neighborhood_id',how='left',validate='one_to_one')
    member_rows=[]
    want=set(base.neighborhood_id.astype(str))
    for path in sorted((a.source_root/'assembled/members').glob('*.parquet')):
        d=pd.read_parquet(path)
        d=d.loc[d.neighborhood_id.astype(str).isin(want)]
        for nid,g in d.groupby('neighborhood_id',sort=False):
            r={'neighborhood_id':str(nid),**spatial_summary(g)}
            member_rows.append(r)
        print(f'processed spatial sensitivity members {path.name}',flush=True)
    z=pd.DataFrame(member_rows)
    if z.neighborhood_id.nunique()!=len(base):
        raise ValueError(f"Expected {len(base)} neighborhoods; got {z.neighborhood_id.nunique()}")
    z=base.merge(z,on='neighborhood_id',validate='one_to_one')
    z.to_parquet(out/'tables/spatial_cutoff_sensitivity_private.parquet',index=False)

    summaries=[]
    base30=np.column_stack([z[f'adj_{p}_fraction_30um'] for p in PAIR_NAMES])
    source30=np.column_stack([z[f'adj_{p}_fraction'] for p in PAIR_NAMES])
    for cutoff in CUTOFFS:
        fr=np.column_stack([z[f'adj_{p}_fraction_{int(cutoff)}um'] for p in PAIR_NAMES])
        for stratum,mask in [('all',np.ones(len(z),bool)),('cell_count_lt10',z.cell_count<10),('cell_count_ge10',z.cell_count>=10)]:
            for j,pair in enumerate(PAIR_NAMES):
                x=base30[mask,j]; y=fr[mask,j]
                ok=np.isfinite(x)&np.isfinite(y)
                rho=float(spearmanr(x[ok],y[ok]).statistic) if ok.sum()>2 else np.nan
                summaries.append({'stratum':stratum,'cutoff_um':int(cutoff),'feature':pair,
                                  'n':int(ok.sum()),'spearman_vs_30um':rho,
                                  'median_absolute_change_vs_30um':float(np.nanmedian(np.abs(x-y))),
                                  'median_abs_baseline_30um':float(np.nanmedian(np.abs(x)))})
        edges=z[f'edge_count_{int(cutoff)}um'].to_numpy(float)
        e30=z.edge_count_30um.to_numpy(float)
        summaries.append({'stratum':'all','cutoff_um':int(cutoff),'feature':'edge_count',
                          'n':int(len(z)),'spearman_vs_30um':float(spearmanr(e30,edges).statistic),
                          'median_absolute_change_vs_30um':float(np.median(np.abs(edges-e30)/np.maximum(e30,1))),
                          'median_abs_baseline_30um':float(np.median(e30))})
        ent=z[f'pair_entropy_{int(cutoff)}um'].to_numpy(float)
        e30ent=z.pair_entropy_30um.to_numpy(float)
        summaries.append({'stratum':'all','cutoff_um':int(cutoff),'feature':'pair_entropy',
                          'n':int(np.isfinite(ent).sum()),'spearman_vs_30um':float(spearmanr(e30ent,ent,nan_policy='omit').statistic),
                          'median_absolute_change_vs_30um':float(np.nanmedian(np.abs(ent-e30ent))),
                          'median_abs_baseline_30um':float(np.nanmedian(np.abs(e30ent)))})
    pd.DataFrame(summaries).to_csv(out/'tables/spatial_cutoff_sensitivity_summary.csv',index=False)
    # Confirm the 30 um reconstruction matches the stored S feature values.
    validation=[]
    for p in PAIR_NAMES:
        x=z[f'adj_{p}_fraction']; y=z[f'adj_{p}_fraction_30um']; ok=x.notna()&y.notna()
        validation.append({'feature':p,'n':int(ok.sum()),'median_absolute_difference':float(np.nanmedian(np.abs(x[ok]-y[ok]))),
                           'spearman':float(spearmanr(x[ok],y[ok]).statistic) if ok.sum()>2 else np.nan})
    pd.DataFrame(validation).to_csv(out/'tables/spatial_30um_reconstruction_check.csv',index=False)
    print(f'saved spatial sensitivity for {len(z)} neighborhoods',flush=True)

if __name__=='__main__': main()
