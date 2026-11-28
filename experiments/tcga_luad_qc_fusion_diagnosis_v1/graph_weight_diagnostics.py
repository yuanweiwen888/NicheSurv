#!/usr/bin/env python3
"""Rebuild sparse KNN graphs only (no Leiden) to summarize edge weights."""
import argparse, importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse

TIERS={'baseline':None,'loose':'keep_qc_loose','moderate':'keep_qc_moderate','strict':'keep_qc_strict'}
QUANTILES=[0,.1,.25,.5,.75,.9,.99,1]

def loadmod(path):
    spec=importlib.util.spec_from_file_location('adaptive',path)
    mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod

def summarize(tier,name,mat):
    x=sparse.triu(mat,k=1).tocoo().data
    return {'tier':tier,'graph':name,'n_undirected_edges':int(len(x)),
            **{f'weight_q{int(q*100):02d}':float(np.quantile(x,q)) for q in QUANTILES},
            'weight_mean':float(x.mean()),'weight_sd':float(x.std()),
            'graph_frobenius_norm':float(sparse.linalg.norm(mat))}

def main():
    p=argparse.ArgumentParser()
    for n in ['source-root','previous-out','out','script']: p.add_argument('--'+n,required=True,type=Path)
    a=p.parse_args(); m=loadmod(a.script)
    base,vraw,_,_=m.load_cohort(a.source_root,a.out/'baseline_labels_for_alignment_private.parquet',a.out/'full_patient_group_folds_reconstructed_private.json')
    base=base.reset_index(drop=True); q=pd.read_parquet(a.out/'neighborhood_qc_metrics_private.parquet').set_index('neighborhood_id').loc[base.neighborhood_id.astype(str)].reset_index()
    raw_all=m.raw_modality_blocks(base,vraw); rows=[]
    for tier,col in TIERS.items():
        mask=np.ones(len(base),bool) if col is None else q[col].fillna(False).to_numpy(bool)
        raw={v:raw_all[v][mask] for v in ['C','S','V']}; sub=base.loc[mask]
        transformed,_,_=m.fit_transform_views(raw,np.arange(len(sub)),np.arange(len(sub)),20261119)
        blocks={v:transformed[v][0] for v in ['C','S','V']}
        graphs={}; dists={}
        for v in ['C','S','V']:
            graphs[v],_,dists[v],_=m.graph_from_knn(blocks[v],15)
            dv=np.asarray(dists[v]).ravel()
            rows.append({'tier':tier,'view':v,'distance_mean':float(dv.mean()),
                         **{f'distance_q{int(qq*100):02d}':float(np.quantile(dv,qq)) for qq in QUANTILES}})
        xcat=np.concatenate([blocks['C'],blocks['V'],blocks['S']],axis=1)
        e1=m.graph_from_knn(xcat,15,local_scaling=False)[0]
        e2=m.sparse_fuse(graphs,{'C':1/3,'S':1/3,'V':1/3})
        e3,_,_,_=m.adaptive_fusion(graphs)
        for name,mat in [*graphs.items(),('E1_concat',e1),('E2_equal',e2),('E3_adaptive',e3)]:
            rows.append(summarize(tier,name,mat))
        print(f'finished graph-weight summary {tier} n={mask.sum()}',flush=True)
    out=a.out/'tables'; out.mkdir(parents=True,exist_ok=True)
    z=pd.DataFrame(rows)
    z[z.graph.notna()].to_csv(out/'graph_weight_distribution.csv',index=False)
    pd.DataFrame([r for r in rows if 'view' in r]).to_csv(out/'knn_distance_distribution.csv',index=False)

if __name__=='__main__': main()
