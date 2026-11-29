#!/usr/bin/env python3
"""Build identifier/coordinate-level private QC action queues."""
from pathlib import Path
import pandas as pd

def main():
    p=Path(__file__).parent/'private'
    r=pd.read_csv(p/'region_quality_derived_full_private.csv.gz',low_memory=False)
    r=r[r.region_state.isin(['review','auto_exclude'])].copy()
    rcols=[c for c in ['slide_id','patient_id','grid_i','grid_j','x0_um','y0_um','estimated_tissue_area_mm2','possible_tissue_area_mm2','region_state','region_quality_score_0_100','focus_laplacian_var','focus_within_slide_robust_z','hematoxylin_od_median','eosin_od_median','hematoxylin_within_slide_robust_z','eosin_within_slide_robust_z','dark_tissue_fraction','possible_fold_or_dark_candidate','review_reason'] if c in r]
    r[rcols].to_csv(p/'region_review_queue_full_private.csv.gz',index=False,compression='gzip')
    n=pd.read_csv(p/'neighborhood_qc_mapping_private.csv.gz',low_memory=False)
    n=n[n.final_qc_state.isin(['review','auto_exclude','low_signal_unassessed'])].copy()
    ncols=[c for c in ['neighborhood_id','patient_id','slide_id','center_x_um','center_y_um','E3_adaptive_graph_CSV','final_qc_state','neighborhood_qc_state','region_state_500um','review_reason_500um','focus_whole_laplacian_var_128','focus_center_laplacian_var_64','confident_tissue_fraction','region_quality_score_0_100'] if c in n]
    n[ncols].to_csv(p/'neighborhood_review_queue_full_private.csv.gz',index=False,compression='gzip')
    w=pd.read_csv(p/'wsi_quality_summary_full_private.csv')
    w=w[w.wsi_qc_status.isin(['需要复核','严重异常'])]
    w.to_csv(p/'wsi_review_queue_full_private.csv',index=False)
    print({'region_review_or_auto':len(r),'neighborhood_review_auto_or_unassessed':len(n),'wsi_review_or_severe':len(w)})

if __name__=='__main__':main()
