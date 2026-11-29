#!/usr/bin/env python3
"""Map raw-WSI QC regions to existing neighborhoods and build reports."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

TILE_UM=500.0

def robust_z(x):
    x=np.asarray(x,dtype=float);med=np.nanmedian(x);mad=np.nanmedian(np.abs(x-med))*1.4826
    if not np.isfinite(mad) or mad<1e-9: mad=np.nanstd(x)
    if not np.isfinite(mad) or mad<1e-9: return np.zeros_like(x)
    return (x-med)/mad

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--source-root',type=Path,required=True)
    ap.add_argument('--diagnostic-root',type=Path,default=None,
        help='private output directory from the prior QC/fusion diagnosis run (required for full phase)')
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--phase',choices=['pilot','full'],default='full')
    ap.add_argument('--review-fraction',type=float,default=.05,
        help='WSI review label when flagged tissue area exceeds this fraction; selected before ARI review')
    a=ap.parse_args(); priv=a.out/'private'; pub=a.out/'public'; pub.mkdir(parents=True,exist_ok=True); priv.mkdir(parents=True,exist_ok=True)
    ss=pd.read_csv(priv/f'slide_quality_{a.phase}_private.csv')
    rr=pd.read_parquet(priv/f'region_quality_{a.phase}_private.parquet')
    manifest=pd.read_csv(a.source_root/'assembled/pilot_manifest.csv',usecols=['slide_id','file_size_bytes','width_level0','height_level0','mpp_x','mpp_y'])
    ss=ss.merge(manifest,on='slide_id',how='left',suffixes=('','_manifest'))
    ss['file_size_metadata_match']=ss.file_size_bytes_observed.eq(ss.file_size_bytes)
    ss['dimension_metadata_match']=ss.width_level0.eq(ss.width_level0_manifest)&ss.height_level0.eq(ss.height_level0_manifest)
    ss['mpp_abs_delta_x']=(ss.mpp_x-ss.mpp_x_manifest).abs(); ss['mpp_abs_delta_y']=(ss.mpp_y-ss.mpp_y_manifest).abs()
    tissue=rr.tissue_fraction_thumb.ge(.02)
    rr['qc_assessable']=tissue&rr.tile_tissue_fraction_hr.ge(.20)
    rr['focus_candidate']=rr.qc_assessable&rr.focus_within_slide_robust_z.le(-2.5)
    stain_z=rr[['hematoxylin_within_slide_robust_z','eosin_within_slide_robust_z']].abs().max(axis=1).fillna(0)
    rr['stain_candidate']=rr.qc_assessable&stain_z.ge(4.5)
    rr['dark_tissue_descriptor']=tissue&rr.dark_tissue_fraction.ge(.35)
    rr['possible_fold_or_dark_candidate']=tissue&rr.dark_tissue_fraction.ge(.90)
    rr['review_reason']=''
    rr.loc[rr.focus_candidate,'review_reason']='low local sharpness'
    rr.loc[rr.stain_candidate,'review_reason']=rr.loc[rr.stain_candidate,'review_reason'].map(lambda x:(x+'; ' if x else '')+'within-slide stain outlier')
    rr['region_state']=np.select([~tissue,tissue&~rr.qc_assessable],['background','low_signal_unassessed'],default='retain')
    rr.loc[rr.focus_candidate|rr.stain_candidate,'region_state']='review'
    fold_dark=rr.possible_fold_or_dark_candidate
    rr.loc[fold_dark&~rr.region_state.eq('auto_exclude'),'region_state']='review'
    rr.loc[fold_dark,'review_reason']=rr.loc[fold_dark,'review_reason'].map(
        lambda x:(x+'; ' if x else '')+'very dark tissue: possible fold/overstain or dense morphology; manual review')
    if 'auto_exclude' in rr:
        rr.loc[rr.auto_exclude.fillna(False),'region_state']='auto_exclude'
    fp=rr.focus_laplacian_var.groupby(rr.slide_id).rank(pct=True)*100
    rr['region_quality_score_0_100']=np.clip(fp.fillna(0)-8*np.clip(stain_z-2,0,3),0,100)
    rr.to_parquet(priv/f'region_quality_derived_{a.phase}_private.parquet',index=False)
    rr.to_csv(priv/f'region_quality_derived_{a.phase}_private.csv.gz',index=False,compression='gzip')
    ss['review_tissue_area_mm2']=rr.loc[rr.region_state.eq('review')].groupby('slide_id').estimated_tissue_area_mm2.sum().reindex(ss.slide_id).fillna(0).to_numpy()
    ss['auto_exclude_tissue_area_mm2']=rr.loc[rr.region_state.eq('auto_exclude')].groupby('slide_id').estimated_tissue_area_mm2.sum().reindex(ss.slide_id).fillna(0).to_numpy()
    ss['unassessable_possible_area_mm2']=rr.loc[rr.region_state.eq('low_signal_unassessed')].groupby('slide_id').possible_tissue_area_mm2.sum().reindex(ss.slide_id).fillna(0).to_numpy()
    region_flag=rr.region_state.isin(['review','auto_exclude'])
    ss['flagged_tissue_area_mm2']=rr.loc[region_flag].groupby('slide_id').estimated_tissue_area_mm2.sum().reindex(ss.slide_id).fillna(0).to_numpy()
    ss['flagged_tissue_area_fraction']=ss.flagged_tissue_area_mm2/ss.tissue_area_est_mm2.replace(0,np.nan)
    ss['auto_exclude_area_fraction']=ss.auto_exclude_tissue_area_mm2/ss.tissue_area_est_mm2.replace(0,np.nan)
    ss['wsi_focus_median_cohort_robust_z']=robust_z(ss.focus_median.to_numpy(float))
    ss['wsi_global_focus_outlier']=ss.wsi_focus_median_cohort_robust_z.le(-3.0)
    ss['possible_scan_band_candidate']=(
        (ss.row_band_peak_robust_z.ge(8)&ss.row_band_extreme_fraction.ge(.05))|
        (ss.col_band_peak_robust_z.ge(8)&ss.col_band_extreme_fraction.ge(.05)))
    ss['wsi_qc_status']=np.select([
        ss.read_status.ne('ok'),ss.auto_exclude_area_fraction.ge(.20),
        ss.wsi_global_focus_outlier,
        ss.possible_scan_band_candidate,
        ss.flagged_tissue_area_fraction.ge(a.review_fraction)|
        (ss.unassessable_possible_area_mm2/ss.tissue_area_possible_mm2.replace(0,np.nan)).ge(.10)],
        ['严重异常','严重异常','需要复核','需要复核','需要复核'],default='正常')
    cols=[c for c in ['slide_id','patient_id','read_status','read_error','file_exists','file_size_bytes_observed','file_size_bytes','file_size_metadata_match','width_level0','height_level0','width_level0_manifest','height_level0_manifest','dimension_metadata_match','mpp_x','mpp_y','mpp_x_manifest','mpp_y_manifest','mpp_abs_delta_x','mpp_abs_delta_y','objective_power','level_count','slide_area_mm2','tissue_area_est_mm2','tissue_area_possible_mm2','tissue_area_fraction','possible_tissue_area_fraction','unassessable_possible_area_mm2','tissue_tiles','assessable_tiles','low_signal_unassessed_tiles','review_tiles','auto_exclude_tiles','review_tissue_area_mm2','auto_exclude_tissue_area_mm2','flagged_tissue_area_fraction','auto_exclude_area_fraction','focus_median','focus_median_cohort_robust_z','wsi_global_focus_outlier','focus_q01','focus_q05','focus_q10','row_band_peak_robust_z','row_band_extreme_fraction','col_band_peak_robust_z','col_band_extreme_fraction','possible_scan_band_candidate','wsi_qc_status'] if c in ss]
    ss[cols].to_csv(priv/f'wsi_quality_summary_{a.phase}_private.csv',index=False)
    # Region status counts, areas and score distribution.
    region_counts=rr.groupby('region_state').agg(n_tiles=('grid_i','size'),tissue_area_mm2=('estimated_tissue_area_mm2','sum'),possible_tissue_area_mm2=('possible_tissue_area_mm2','sum')).reset_index()
    region_counts['tile_fraction']=region_counts.n_tiles/len(rr)
    region_counts.to_csv(priv/f'region_state_summary_{a.phase}_private.csv',index=False)
    # Match each existing 8,409 neighborhood center to its 500-um region.
    if a.phase=='full':
        if a.diagnostic_root is None:
            ap.error('--diagnostic-root is required for full phase')
        source_qc=a.diagnostic_root/'neighborhood_qc_metrics_private.parquet'
        labels=a.diagnostic_root/'tables/baseline_medoid_labels_private.parquet'
        q=pd.read_parquet(source_qc)
        lab=pd.read_parquet(labels)
        q=q.merge(lab[['neighborhood_id','E3_adaptive_graph_CSV']],on='neighborhood_id',how='left',validate='one_to_one')
        q['grid_i']=(q.center_x_um/TILE_UM).astype(int); q['grid_j']=(q.center_y_um/TILE_UM).astype(int)
        mapped=q.merge(rr[['slide_id','grid_i','grid_j','region_state','region_quality_score_0_100','focus_laplacian_var','focus_within_slide_robust_z','review_reason']],on=['slide_id','grid_i','grid_j'],how='left',validate='many_to_one')
        mapped=mapped.rename(columns={'region_state':'region_state_500um','region_quality_score_0_100':'region_score_500um','review_reason':'review_reason_500um'})
        direct_path=priv/'neighborhood_wsi_qc_full_private.parquet'
        if direct_path.exists():
            direct=pd.read_parquet(direct_path)
            use=['neighborhood_id','focus_whole_laplacian_var_128','focus_center_laplacian_var_64','confident_tissue_fraction','qc_assessable','neighborhood_qc_state','region_quality_score_0_100','severe_blur_candidate','focus_review_candidate','stain_review_candidate']
            mapped=mapped.merge(direct[use],on='neighborhood_id',how='left',validate='one_to_one')
            mapped['final_qc_state']=mapped.neighborhood_qc_state.fillna(mapped.region_state_500um).fillna('background')
            auto=mapped.neighborhood_qc_state.eq('auto_exclude')|mapped.region_state_500um.eq('auto_exclude')
            mapped.loc[auto,'final_qc_state']='auto_exclude'
            review=mapped.neighborhood_qc_state.eq('review')|mapped.region_state_500um.eq('review')
            mapped.loc[review & ~auto,'final_qc_state']='review'
            # The local crop is the assignment unit for an existing
            # neighborhood. A clear, assessable center crop overrides a
            # coarse-grid background/low-signal label; coarse review flags
            # still propagate as review.
            direct_retain=mapped.neighborhood_qc_state.eq('retain')
            mapped.loc[direct_retain & ~review & ~auto,'final_qc_state']='retain'
            direct_low=mapped.neighborhood_qc_state.eq('low_signal_unassessed')
            mapped.loc[direct_low & ~review & ~auto,'final_qc_state']='low_signal_unassessed'
            mapped['qc_resolution']='113um_raw_wsi_neighborhood_crop_plus_500um_macro_grid'
        else:
            mapped['final_qc_state']=mapped.region_state_500um.fillna('background')
            mapped['qc_resolution']='500um_raw_wsi_macro_grid_only'
        mapped.to_parquet(priv/'neighborhood_qc_mapping_private.parquet',index=False)
        mapped.to_csv(priv/'neighborhood_qc_mapping_private.csv.gz',index=False,compression='gzip')
        def summarize(x,name):
            n=len(x); st=x.final_qc_state.value_counts()
            return {'group':name,'n_neighborhoods':n,'retain':int(st.get('retain',0)),'review':int(st.get('review',0)),
                    'low_signal_unassessed':int(st.get('low_signal_unassessed',0)),
                    'auto_exclude':int(st.get('auto_exclude',0)),'background_or_unmapped':int(st.get('background',0)+x.final_qc_state.isna().sum()),
                    'retained_pct':float(100*st.get('retain',0)/n) if n else np.nan}
        nrows=[summarize(mapped,'all 8409 neighborhoods'),summarize(mapped[mapped.E3_adaptive_graph_CSV.eq(15)],'previous E3 Niche 15')]
        if 'neighborhood_qc_state' in mapped:
            nrows[0]['mapping_complete_pct']=float((mapped.region_state_500um.notna()&mapped.neighborhood_qc_state.notna()).mean()*100)
            m15=mapped.E3_adaptive_graph_CSV.eq(15)
            nrows[1]['mapping_complete_pct']=float((mapped.loc[m15,'region_state_500um'].notna()&mapped.loc[m15,'neighborhood_qc_state'].notna()).mean()*100)
        else:
            nrows[0]['mapping_complete_pct']=float(mapped.region_state_500um.notna().mean()*100)
            m15=mapped.E3_adaptive_graph_CSV.eq(15)
            nrows[1]['mapping_complete_pct']=float(mapped.loc[m15,'region_state_500um'].notna().mean()*100)
        nsum=pd.DataFrame(nrows)
        nsum.to_csv(priv/'neighborhood_qc_mapping_summary_private.csv',index=False)
        pd.DataFrame([{'niche':int(k),'n':len(g),'retain':int(g.final_qc_state.eq('retain').sum()),
            'review':int(g.final_qc_state.eq('review').sum()),'auto_exclude':int(g.final_qc_state.eq('auto_exclude').sum()),
            'low_signal_unassessed':int(g.final_qc_state.eq('low_signal_unassessed').sum()),
            'median_whole_focus':float(g.focus_whole_laplacian_var_128.median()) if 'focus_whole_laplacian_var_128' in g else np.nan}
            for k,g in mapped.groupby('E3_adaptive_graph_CSV',dropna=False)]).to_csv(priv/'neighborhood_qc_by_old_niche_private.csv',index=False)
        cats=['retain','review','auto_exclude','low_signal_unassessed']
        fig,ax=plt.subplots(figsize=(8,4.5)); xx=np.arange(2); width=.19
        for i,cat in enumerate(cats):
            vals=[nrows[0].get(cat,0),nrows[1].get(cat,0)]
            ax.bar(xx+(i-1.5)*width,vals,width,label=cat.replace('_',' '))
        ax.set_xticks(xx,['All neighborhoods','Previous Niche 15']);ax.set_ylabel('Neighborhood count')
        ax.set_title('Raw-WSI neighborhood QC mapping');ax.legend(frameon=False,ncol=2);fig.tight_layout()
        fig.savefig(pub/'neighborhood_qc_mapping_full.png',dpi=180);plt.close(fig)
    # Plot cohort-level summaries only: safe for the public report.
    plt.figure(figsize=(7,4.2))
    order=['正常','需要复核','严重异常']; counts=ss.wsi_qc_status.value_counts().reindex(order,fill_value=0)
    bars=plt.bar(['Normal','Review','Severe'],counts.values,color=['#3D8B6E','#E7A847','#BC5B58'])
    plt.ylabel('WSI count'); plt.title(f'WSI QC status (n={len(ss)})'); plt.ylim(0,max(1,int(counts.max()*1.2)))
    for b,v in zip(bars,counts.values): plt.text(b.get_x()+b.get_width()/2,v+.15,str(int(v)),ha='center')
    plt.tight_layout(); plt.savefig(pub/f'wsi_qc_status_{a.phase}.png',dpi=180); plt.close()
    plt.figure(figsize=(7,4.2))
    labs=region_counts.region_state.tolist(); vals=region_counts.possible_tissue_area_mm2.tolist()
    plt.bar(labs,vals,color=[{'background':'#b8bec3','retain':'#3D8B6E','review':'#E7A847','auto_exclude':'#BC5B58'}.get(x,'#777') for x in labs])
    plt.ylabel('Estimated tissue area (mm^2)'); plt.title('Mapped tissue area by region state'); plt.tight_layout(); plt.savefig(pub/f'region_area_{a.phase}.png',dpi=180); plt.close()
    # Public aggregate table omits slide and patient identifiers.
    area=float(ss.tissue_area_est_mm2.sum()); area_hi=float(ss.tissue_area_possible_mm2.sum()); rev=float(ss.review_tissue_area_mm2.sum()); exc=float(ss.auto_exclude_tissue_area_mm2.sum()); unassess=float(ss.unassessable_possible_area_mm2.sum())
    aggregate={'phase':a.phase,'n_wsis':int(len(ss)),'readable_wsis':int(ss.read_status.eq('ok').sum()),
        'normal_wsis':int((ss.wsi_qc_status=='正常').sum()),'review_wsis':int((ss.wsi_qc_status=='需要复核').sum()),
        'severe_wsis':int((ss.wsi_qc_status=='严重异常').sum()),'estimated_tissue_area_lower_mm2':area,'possible_tissue_area_upper_mm2':area_hi,
        'review_area_mm2':rev,'review_area_pct_of_confident_tissue':100*rev/area if area else np.nan,
        'auto_exclude_area_mm2':exc,'auto_exclude_area_pct':100*exc/area if area else np.nan,
        'unassessable_low_signal_possible_area_mm2':unassess,'unassessable_pct_of_possible_tissue':100*unassess/area_hi if area_hi else np.nan,
        'region_tiles':int(len(rr)),'review_tiles':int(rr.region_state.eq('review').sum()),
        'low_signal_unassessed_tiles':int(rr.region_state.eq('low_signal_unassessed').sum()),
        'auto_exclude_tiles':int(rr.region_state.eq('auto_exclude').sum()),
        'quality_score_median':float(rr.loc[rr.qc_assessable,'region_quality_score_0_100'].median())}
    nsummary=priv/'neighborhood_qc_mapping_summary_private.csv'
    if a.phase=='full' and nsummary.exists():
        ns=pd.read_csv(nsummary)
        if len(ns)>=2:
            alln,n15=ns.iloc[0],ns.iloc[1]
            for prefix,row in [('neighborhoods',alln),('previous_niche15',n15)]:
                for key in ['n_neighborhoods','retain','review','auto_exclude','low_signal_unassessed','background_or_unmapped','retained_pct','mapping_complete_pct']:
                    aggregate[f'{prefix}_{key}']=float(row[key]) if key in row else np.nan
    (pub/f'cohort_aggregate_{a.phase}.json').write_text(json.dumps(aggregate,ensure_ascii=False,indent=2))
    print(json.dumps(aggregate,ensure_ascii=False))

if __name__=='__main__': main()
