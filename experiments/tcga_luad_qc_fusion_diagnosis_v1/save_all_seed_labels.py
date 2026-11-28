#!/usr/bin/env python3
"""Persist every full-sample seed label after the comparison run."""
from __future__ import annotations
import argparse, importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

SEEDS=list(range(20261128,20261138))
TIERS={"baseline":None,"loose":"keep_qc_loose","moderate":"keep_qc_moderate","strict":"keep_qc_strict"}
METHODS=["E1_concat_CVS","E2_equal_graph_CSV","E3_adaptive_graph_CSV","E4_C_only","E4_S_only","E4_V_only",
         "E5_equal_graph_CS","E5_equal_graph_CV","E5_equal_graph_SV"]

def loadmod(p):
    spec=importlib.util.spec_from_file_location('adaptive',p); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

def cross_patient_knn(x, patients, k, mod):
    n=len(x); counts=pd.Series(patients).value_counts(); request=min(n,k+int(counts.max()))
    from sklearn.neighbors import NearestNeighbors
    nn=NearestNeighbors(n_neighbors=request,metric='cosine',algorithm='brute',n_jobs=1).fit(x)
    dist,ind=nn.kneighbors(x); kept=np.zeros((n,k),np.int32); dk=np.zeros((n,k),float)
    for i in range(n):
        ok=[(float(d),int(j)) for d,j in zip(dist[i],ind[i]) if patients[j]!=patients[i] and j!=i]
        if len(ok)<k: raise ValueError(f'Only {len(ok)} cross-patient neighbors at row {i}')
        for z,(d,j) in enumerate(ok[:k]): kept[i,z]=j; dk[i,z]=d
    scale=np.maximum(dk[:,-1],1e-6); sim=np.exp(-(dk**2)/(scale[:,None]*scale[kept]+1e-12))
    from scipy import sparse
    g=sparse.csr_matrix((sim.ravel(),(np.repeat(np.arange(n),k),kept.ravel())),shape=(n,n)).maximum(sparse.csr_matrix((sim.ravel(),(np.repeat(np.arange(n),k),kept.ravel())),shape=(n,n)).T).tocsr()
    g.setdiag(0); g.eliminate_zeros(); g/=max(float(sparse.linalg.norm(g)),1e-12)
    return g

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--source-root',required=True,type=Path); ap.add_argument('--previous-out',required=True,type=Path)
    ap.add_argument('--out',required=True,type=Path); ap.add_argument('--script',required=True,type=Path)
    a=ap.parse_args(); out=a.out; mod=loadmod(a.script)
    base,v113,_,_=mod.load_cohort(a.source_root,out/'baseline_labels_for_alignment_private.parquet',out/'full_patient_group_folds_reconstructed_private.json')
    base=base.reset_index(drop=True)
    q=pd.read_parquet(out/'neighborhood_qc_metrics_private.parquet').set_index('neighborhood_id').loc[base.neighborhood_id.astype(str)].reset_index()
    masks={'baseline':np.ones(len(base),bool)}
    for t,col in TIERS.items():
        if col: masks[t]=q[col].fillna(False).to_numpy(bool)
    raw_all=mod.raw_modality_blocks(base,v113)
    output=[]; check=[]
    for tier,mask in masks.items():
        sub=base.loc[mask].reset_index(drop=True); pats=sub.patient_id.astype(str).to_numpy()
        raw={view:raw_all[view][mask] for view in ['C','S','V']}
        trans,_,_=mod.fit_transform_views(raw,np.arange(len(sub)),np.arange(len(sub)),20261119)
        blocks={view:trans[view][0] for view in ['C','S','V']}
        suite=mod.make_full_suite(blocks,pats,15,2.0,SEEDS)
        method_graphs,weights,trace,labels_long,metrics,pair_stability,labels_matrix,diags,cache=suite
        labels_long['tier']=tier
        labels_long['neighborhood_id']=sub.neighborhood_id.astype(str).to_numpy()[labels_long.row_index.to_numpy(int)]
        labels_long['patient_id']=pats[labels_long.row_index.to_numpy(int)]
        output.append(labels_long[['tier','method','seed','row_index','neighborhood_id','patient_id','niche_label']])
        # Exact medoid agreement is a guard against differences between this
        # persistence pass and the already summarized comparison pass.
        saved=pd.read_parquet(out/f'tables/{tier}_medoid_labels_private.parquet').set_index('neighborhood_id')
        for method in METHODS:
            arrs=labels_matrix[method]
            pair=[adjusted_rand_score(arrs[i],arrs[j]) for i in range(len(arrs)) for j in range(i+1,len(arrs))]
            medoid=int(np.argmax([np.mean([adjusted_rand_score(arrs[i],arrs[j]) for j in range(len(arrs)) if i!=j]) for i in range(len(arrs))]))
            direct=adjusted_rand_score(saved.loc[sub.neighborhood_id.astype(str),method].to_numpy(),arrs[medoid])
            check.append({'tier':tier,'method':method,'medoid_seed':SEEDS[medoid],'medoid_ARI_vs_comparison_run':float(direct),
                          'cross_seed_ARI_median':float(np.median(pair))})
        vgraph=cross_patient_knn(blocks['V'],pats,15,mod)
        for seed in SEEDS:
            labels,nc,quality=mod.leiden(vgraph,2.0,seed)
            output.append(pd.DataFrame({'tier':tier,'method':'E4_V_cross_patient_knn','seed':int(seed),
                'row_index':np.arange(len(sub)),'neighborhood_id':sub.neighborhood_id.astype(str).to_numpy(),
                'patient_id':pats,'niche_label':labels}))
        print(f'persisted all full-sample seed labels: {tier} n={len(sub)}',flush=True)
    pd.concat(output,ignore_index=True).to_parquet(out/'tables/full_sample_labels_all_seeds_private.parquet',index=False)
    pd.DataFrame(check).to_csv(out/'tables/all_seed_label_reproduction_check.csv',index=False)
    print('saved all seed label assignments',flush=True)

if __name__=='__main__': main()
