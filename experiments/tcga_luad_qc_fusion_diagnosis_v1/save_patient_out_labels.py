#!/usr/bin/env python3
"""Persist primary-method patient-out label assignments for each QC tier."""
from __future__ import annotations
import argparse, importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

SEEDS=[20261128,20261129,20261130,20261131,20261132]
PRIMARY=['E1_concat_CVS','E2_equal_graph_CSV','E3_adaptive_graph_CSV']

def loadmod(p):
    spec=importlib.util.spec_from_file_location('adaptive',p); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

def main():
    ap=argparse.ArgumentParser()
    for arg in ['source-root','previous-out','out','script']:
        ap.add_argument('--'+arg,required=True,type=Path)
    a=ap.parse_args(); m=loadmod(a.script)
    base,vraw,folds,_=m.load_cohort(a.source_root,a.out/'baseline_labels_for_alignment_private.parquet',
                                      a.out/'full_patient_group_folds_reconstructed_private.json')
    base=base.reset_index(drop=True); q=pd.read_parquet(a.out/'neighborhood_qc_metrics_private.parquet')
    q=q.set_index('neighborhood_id').loc[base.neighborhood_id.astype(str)].reset_index()
    masks={'loose':q.keep_qc_loose.to_numpy(bool),'moderate':q.keep_qc_moderate.to_numpy(bool),'strict':q.keep_qc_strict.to_numpy(bool)}
    raw=m.raw_modality_blocks(base,vraw); rows=[]; summaries=[]
    old_views=m.METHOD_VIEWS
    m.METHOD_VIEWS={'E2_equal_graph_CSV':m.VIEWS,'E3_adaptive_graph_CSV':m.VIEWS}
    try:
        for tier,mask in masks.items():
            for fold in folds:
                trp=set(map(str,fold['train_patients'])); vap=set(map(str,fold['validation_patients']))
                tr=np.flatnonzero(mask & base.patient_id.astype(str).isin(trp).to_numpy())
                va=np.flatnonzero(mask & base.patient_id.astype(str).isin(vap).to_numpy())
                z,_,_=m.fit_transform_views(raw,tr,va,20261119)
                result=m.run_method_suite({v:z[v][0] for v in m.VIEWS},{v:z[v][1] for v in m.VIEWS},
                    base.iloc[tr].patient_id.astype(str).to_numpy(),base.iloc[va].patient_id.astype(str).to_numpy(),
                    15,2.0,SEEDS,int(fold['fold']))
                cmetrics,cstab,predictions,train_labels,confidences,traces,weights,_,diags,_=result
                val=base.iloc[va][['neighborhood_id','patient_id']].reset_index(drop=True)
                for method in PRIMARY:
                    labs=predictions[(int(fold['fold']),method)]
                    conf=confidences[(int(fold['fold']),method)]
                    for seed,y,c in zip(SEEDS,labs,conf):
                        d=val.copy(); d['tier']=tier; d['fold']=int(fold['fold']); d['method']=method
                        d['seed']=int(seed); d['predicted_niche_label']=np.asarray(y,dtype=np.int32)
                        d['vote_confidence']=np.asarray(c,dtype=float); rows.append(d)
                for r in cstab.to_dict('records'):
                    r['tier']=tier; summaries.append(r)
                print(f'persisted patient-out labels tier={tier} fold={fold["fold"]}',flush=True)
    finally:
        m.METHOD_VIEWS=old_views
    prev=pd.read_parquet(a.previous_out/'tables/cv_predictions_private.parquet')
    prev=prev.loc[prev.method.isin(PRIMARY),['fold','method','seed','neighborhood_id','patient_id','validation_label','vote_confidence']].copy()
    prev=prev.rename(columns={'validation_label':'predicted_niche_label'}); prev['tier']='baseline'
    prev=prev[['tier','fold','method','seed','neighborhood_id','patient_id','predicted_niche_label','vote_confidence']]
    result=pd.concat([prev,*rows],ignore_index=True)
    result.to_parquet(a.out/'tables/cv_primary_validation_labels_private.parquet',index=False)
    pd.DataFrame(summaries).to_csv(a.out/'tables/cv_primary_label_stability_recomputed.csv',index=False)
    print(f'saved {len(result)} patient-out assignments',flush=True)

if __name__=='__main__': main()
