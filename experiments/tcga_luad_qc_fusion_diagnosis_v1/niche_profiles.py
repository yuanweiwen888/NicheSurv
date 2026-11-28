#!/usr/bin/env python3
"""Build aggregate C/S/V and tissue-quality profiles for primary medoid niches."""
from __future__ import annotations
import argparse, importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import normalize

TYPES=['Neoplastic','Inflammatory','Connective','Dead','Epithelial']
PAIRS=[f'{TYPES[i]}__{TYPES[j]}' for i in range(5) for j in range(i,5)]
TIERS=['baseline','loose','moderate','strict']
METHODS=['E1_concat_CVS','E2_equal_graph_CSV','E3_adaptive_graph_CSV']

def loadmod(p):
    spec=importlib.util.spec_from_file_location('adaptive',p); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

def main():
    ap=argparse.ArgumentParser()
    for arg in ['source-root','previous-out','out','script']:
        ap.add_argument('--'+arg,required=True,type=Path)
    a=ap.parse_args(); m=loadmod(a.script)
    base,vraw,_,_=m.load_cohort(a.source_root,a.out/'baseline_labels_for_alignment_private.parquet',a.out/'full_patient_group_folds_reconstructed_private.json')
    base=base.reset_index(drop=True); q=pd.read_parquet(a.out/'neighborhood_qc_metrics_private.parquet').set_index('neighborhood_id').loc[base.neighborhood_id.astype(str)].reset_index()
    raw_all=m.raw_modality_blocks(base,vraw)
    masks={'baseline':np.ones(len(base),bool),'loose':q.keep_qc_loose.to_numpy(bool),
           'moderate':q.keep_qc_moderate.to_numpy(bool),'strict':q.keep_qc_strict.to_numpy(bool)}
    rows=[]; graph_rows=[]
    for tier,mask in masks.items():
        sub=base.loc[mask].reset_index(drop=True); qs=q.loc[mask].reset_index(drop=True)
        raw={v:raw_all[v][mask] for v in ['C','S','V']}
        trans,preproc,_=m.fit_transform_views(raw,np.arange(len(sub)),np.arange(len(sub)),20261119)
        blocks={v:trans[v][0] for v in ['C','S','V']}
        view_graphs={v:m.graph_from_knn(blocks[v],15)[0] for v in ['C','S','V']}
        graph_edges={}
        for v,gmat in view_graphs.items():
            edge=m.sparse.triu(gmat,k=1).tocoo()
            graph_edges[v]=(edge.row,edge.col,edge.data)
        vpc=preproc['pca'].transform(raw['V'])
        for method in METHODS:
            labels=pd.read_parquet(a.out/f'tables/{tier}_medoid_labels_private.parquet')
            labs=labels.set_index('neighborhood_id').loc[sub.neighborhood_id.astype(str),method].to_numpy(np.int32)
            for lab in sorted(np.unique(labs)):
                ix=np.flatnonzero(labs==lab); g=sub.iloc[ix]; qg=qs.iloc[ix]
                denom=g[[f'{t}_count' for t in TYPES]].sum(axis=1).replace(0,np.nan)
                row={'tier':tier,'method':method,'niche_label':int(lab),'n_neighborhoods':int(len(ix)),
                     'patient_coverage':int(g.patient_id.nunique()),'median_cells':float(g.cell_count_C.median()) if 'cell_count_C' in g else float(denom.median()),
                     'median_log_density':float(g.log1p_density.median()),'mean_edge_count':float(g.edge_count.mean()),
                     'median_edge_count':float(g.edge_count.median()),'mean_edge_pair_entropy':float(g.edge_type_pair_entropy.mean()),
                     'mean_same_type_edge_fraction':float(g.same_type_edge_fraction.mean()),
                     'mean_center_focus':float(qg.center_focus_laplacian_var_64.mean()),'low_focus_fraction':float(qg.flag_focus_low.mean()),
                     'mean_segmentation_confidence':float(qg.member_confidence_mean.mean()),
                     'technical_flag_fraction':float(qg.technical_flag_count_direct.gt(0).mean()),
                     'low_spatial_support_fraction':float(qg.flag_spatial_support_low.mean()),
                     'low_cell_count_fraction':float(qg.flag_low_cell_count_context_only.mean())}
                for t in TYPES: row[f'{t}_proportion_mean']=float((g[f'{t}_count']/denom).mean())
                for p in PAIRS:
                    row[f'adj_{p}_fraction_mean']=float(g[f'adj_{p}_fraction'].mean()) if f'adj_{p}_fraction' in g else np.nan
                    row[f'z_score_{p}_mean']=float(g[f'z_score_{p}'].mean()) if f'z_score_{p}' in g else np.nan
                    row[f'nn_{p}_support_mean']=float(g[f'nn_{p}_support'].mean()) if f'nn_{p}_support' in g else np.nan
                for v in ['C','S','V']:
                    x=blocks[v][ix]; centroid=normalize(x.mean(axis=0,keepdims=True),norm='l2')
                    row[f'{v}_mean_cosine_distance_to_centroid']=float(np.mean(1-(x@centroid.T).ravel()))
                for j in range(min(8,vpc.shape[1])): row[f'CONCH_PC{j+1}_mean']=float(vpc[ix,j].mean())
                rows.append(row)
                for v,(er,ec,ew) in graph_edges.items():
                    same=labs[er]==labs[ec]
                    touches=(labs[er]==lab)|(labs[ec]==lab)
                    within=(labs[er]==lab)&(labs[ec]==lab)
                    graph_rows.append({'tier':tier,'method':method,'niche_label':int(lab),'view_graph':v,
                        'n_neighborhoods':int(len(ix)),'same_niche_edge_fraction_global':float(same.mean()),
                        'niche_edge_weight_fraction_global':float(ew[within].sum()/max(ew.sum(),1e-12)),
                        'within_niche_edge_weight_purity':float(ew[within].sum()/max(ew[touches].sum(),1e-12)) if touches.any() else np.nan})
        print(f'profiled primary niches: {tier} n={len(sub)}',flush=True)
    pd.DataFrame(rows).to_csv(a.out/'tables/primary_niche_profiles.csv',index=False)
    pd.DataFrame(graph_rows).to_csv(a.out/'tables/niche_view_graph_support.csv',index=False)
    print(f'saved {len(rows)} aggregate niche profiles',flush=True)

if __name__=='__main__': main()
