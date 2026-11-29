#!/usr/bin/env python3
"""Direct raw-WSI focus/stain audit at existing neighborhood centers."""
from __future__ import annotations
import argparse,json,math
from pathlib import Path
import cv2
import numpy as np
import openslide
import pandas as pd
from PIL import Image

PATCH_UM=113.0
TARGET_MPP=.5
SEED=20261129

def masks(rgb):
    a=np.asarray(rgb,dtype=np.uint8); mean=a.mean(2); sat=a.max(2).astype(np.int16)-a.min(2).astype(np.int16); valid=mean>8
    possible=valid&(((sat>5)&(mean<252))|(mean<230))
    confident=valid&(((sat>12)&(mean<250))|(mean<185))
    return possible,confident

def robust_z(x):
    x=np.asarray(x,float); med=np.nanmedian(x); mad=np.nanmedian(np.abs(x-med))*1.4826
    if not np.isfinite(mad) or mad<1e-9: mad=np.nanstd(x)
    if not np.isfinite(mad) or mad<1e-9: return np.zeros_like(x)
    return (x-med)/mad

def hed(rgb,mask):
    a=np.asarray(rgb,dtype=np.float32); od=-np.log((a+1)/256)
    h=od@np.array([.65,.70,.29],np.float32); e=od@np.array([.07,.99,.11],np.float32)
    if not mask.any(): return np.nan,np.nan
    return float(np.median(h[mask])),float(np.median(e[mask]))

def lapvar(gray,mask):
    if mask.sum()<32:return np.nan
    lap=cv2.Laplacian(gray,cv2.CV_64F,ksize=3)
    return float(lap[mask].var())

def crop_metrics(slide,row):
    p=slide.properties
    mppx=float(p.get(openslide.PROPERTY_NAME_MPP_X,row.mpp_x)); mppy=float(p.get(openslide.PROPERTY_NAME_MPP_Y,row.mpp_y))
    down=np.asarray(slide.level_downsamples,float); level=int(np.argmin(np.abs(mppx*down-TARGET_MPP))); actual_x=mppx*down[level]; actual_y=mppy*down[level]
    side_x=max(32,int(round(PATCH_UM/actual_x))); side_y=max(32,int(round(PATCH_UM/actual_y)))
    requested_um_x=side_x*actual_x; requested_um_y=side_y*actual_y
    left_um=float(row.center_x_um)-requested_um_x/2; top_um=float(row.center_y_um)-requested_um_y/2
    left_um=min(max(0,left_um),slide.dimensions[0]*mppx-requested_um_x); top_um=min(max(0,top_um),slide.dimensions[1]*mppy-requested_um_y)
    x0=max(0,int(round(left_um/mppx))); y0=max(0,int(round(top_um/mppy)))
    rw=max(1,min(side_x,int(math.ceil(max(1,slide.dimensions[0]-x0)/down[level]))))
    rh=max(1,min(side_y,int(math.ceil(max(1,slide.dimensions[1]-y0)/down[level]))))
    im=np.asarray(slide.read_region((x0,y0),level,(rw,rh)).convert('RGB'))
    # Resize image and masks at a fixed physical scale; the central focus patch
    # is separately evaluated around the stored neighborhood anchor.
    poss,conf=masks(im); gray=cv2.cvtColor(im,cv2.COLOR_RGB2GRAY)
    im128=cv2.resize(im,(128,128),interpolation=cv2.INTER_AREA); conf128=cv2.resize(conf.astype(np.uint8),(128,128),interpolation=cv2.INTER_NEAREST).astype(bool)
    g128=cv2.cvtColor(im128,cv2.COLOR_RGB2GRAY)
    whole=lapvar(g128,conf128)
    gx=cv2.Sobel(g128,cv2.CV_32F,1,0,ksize=3); gy=cv2.Sobel(g128,cv2.CV_32F,0,1,ksize=3)
    ten=float(np.mean(gx[conf128]**2+gy[conf128]**2)) if conf128.sum()>=32 else np.nan
    # Locate the anchor within the clipped crop, then read a 24-um central field.
    cx=int(round((float(row.center_x_um)-left_um)/actual_x)); cy=int(round((float(row.center_y_um)-top_um)/actual_y))
    halfx=max(8,int(round(12/actual_x))); halfy=max(8,int(round(12/actual_y)))
    x1=max(0,cx-halfx); x2=min(im.shape[1],cx+halfx); y1=max(0,cy-halfy); y2=min(im.shape[0],cy+halfy)
    center=im[y1:y2,x1:x2]
    if center.size:
        cmask=masks(center)[1]; cgray=cv2.cvtColor(center,cv2.COLOR_RGB2GRAY)
        center64=cv2.resize(cgray,(64,64),interpolation=cv2.INTER_AREA)
        cmask64=cv2.resize(cmask.astype(np.uint8),(64,64),interpolation=cv2.INTER_NEAREST).astype(bool)
        central=lapvar(center64,cmask64)
        center_coverage=float(cmask.mean())
    else: central=np.nan; center_coverage=0.0
    h,e=hed(im,conf)
    return {"focus_whole_laplacian_var_128":whole,"focus_center_laplacian_var_64":central,
        "focus_tenengrad_128":ten,"possible_tissue_fraction":float(poss.mean()),
        "confident_tissue_fraction":float(conf.mean()),"center_confident_tissue_fraction":center_coverage,
        "hematoxylin_od_median":h,"eosin_od_median":e,
        "patch_in_bounds_fraction":float((rw*rh)/(side_x*side_y)),"read_level":level,"read_mpp_um_px":actual_x,
        "patch_x0_um":left_um,"patch_y0_um":top_um}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--source-root',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--diagnostic-root',type=Path,required=True,
                    help='private output directory from the prior QC/fusion diagnosis run')
    ap.add_argument('--phase',choices=['pilot','full'],required=True)
    ap.add_argument('--severe-whole-focus',type=float,default=50.0);ap.add_argument('--severe-center-focus',type=float,default=25.0)
    ap.add_argument('--review-whole-focus',type=float,default=100.0);ap.add_argument('--review-center-focus',type=float,default=50.0)
    ap.add_argument('--robust-z-threshold',type=float,default=-2.5);ap.add_argument('--min-confident-coverage',type=float,default=.20)
    a=ap.parse_args(); p=a.out/'private';p.mkdir(parents=True,exist_ok=True)
    qcpath=a.diagnostic_root/'neighborhood_qc_metrics_private.parquet'
    d=pd.read_parquet(qcpath)
    if a.phase=='pilot':
        ids=pd.read_csv(p/'pilot_selection.csv').slide_id.astype(str)
        d=d[d.slide_id.astype(str).isin(ids)].copy()
    manifest=pd.read_csv(a.source_root/'assembled/pilot_manifest.csv').set_index('slide_id')
    rows=[]
    for sid,g in d.groupby('slide_id',sort=False):
        mr=manifest.loc[str(sid)]; slide=openslide.OpenSlide(str(mr.raw_path))
        for r in g.itertuples(index=False):
            row=pd.Series(r._asdict())
            metrics=crop_metrics(slide,row)
            rows.append({"neighborhood_id":str(r.neighborhood_id),"patient_id":str(r.patient_id),"slide_id":str(sid),
                "center_x_um":float(r.center_x_um),"center_y_um":float(r.center_y_um),
                "prior_center_focus_laplacian_var_64":float(r.center_focus_laplacian_var_64),**metrics})
        slide.close();print(f'{a.phase}: WSI neighborhood crops {len(rows)}',flush=True)
    x=pd.DataFrame(rows)
    x['qc_assessable']=(x.confident_tissue_fraction.ge(a.min_confident_coverage)&x.patch_in_bounds_fraction.ge(.8))
    x['focus_whole_robust_z']=np.nan; x['focus_center_robust_z']=np.nan
    x['hematoxylin_robust_z']=np.nan; x['eosin_robust_z']=np.nan
    for sid,ix in x.groupby('slide_id').groups.items():
        m=x.loc[ix,'qc_assessable']
        for col,zcol in [('focus_whole_laplacian_var_128','focus_whole_robust_z'),('focus_center_laplacian_var_64','focus_center_robust_z'),
                         ('hematoxylin_od_median','hematoxylin_robust_z'),('eosin_od_median','eosin_robust_z')]:
            vals=x.loc[ix,col].to_numpy(float); vals[~m.to_numpy()]=np.nan
            x.loc[ix,zcol]=robust_z(vals)
    # The absolute two-scale rule captures blur that occupies most of a slide
    # and therefore is invisible to within-slide robust-z scoring.
    x['severe_blur_candidate']=x.qc_assessable&(x.focus_whole_laplacian_var_128<a.severe_whole_focus)&(x.focus_center_laplacian_var_64<a.severe_center_focus)
    x['absolute_focus_review_candidate']=x.qc_assessable&(x.focus_whole_laplacian_var_128<a.review_whole_focus)&(x.focus_center_laplacian_var_64<a.review_center_focus)
    x['focus_review_candidate']=x.qc_assessable&((x.focus_whole_robust_z<=a.robust_z_threshold)|(x.focus_center_robust_z<=a.robust_z_threshold)|x.absolute_focus_review_candidate)
    zst=pd.concat([x.hematoxylin_robust_z.abs(),x.eosin_robust_z.abs()],axis=1).max(axis=1)
    x['stain_review_candidate']=x.qc_assessable&zst.ge(4.5)
    x['neighborhood_qc_state']=np.select([~x.qc_assessable,x.severe_blur_candidate,x.focus_review_candidate|x.stain_review_candidate],
        ['low_signal_unassessed','auto_exclude','review'],default='retain')
    x['region_quality_score_0_100']=np.clip(x.focus_whole_laplacian_var_128.groupby(x.slide_id).rank(pct=True)*100-8*np.clip(zst-2,0,3),0,100)
    x['focus_threshold_locked']=a.severe_whole_focus;x['focus_z_threshold_locked']=a.robust_z_threshold
    x.to_parquet(p/f'neighborhood_wsi_qc_{a.phase}_private.parquet',index=False)
    x.to_csv(p/f'neighborhood_wsi_qc_{a.phase}_private.csv.gz',index=False,compression='gzip')
    config={"phase":a.phase,"patch_um":PATCH_UM,"target_mpp_um_px":TARGET_MPP,"min_confident_tissue_fraction":a.min_confident_coverage,
        "focus_robust_z_threshold":a.robust_z_threshold,
        "severe_whole_focus_laplacian_var_128_below":a.severe_whole_focus,
        "severe_center_focus_laplacian_var_64_below":a.severe_center_focus,
        "review_whole_focus_laplacian_var_128_below":a.review_whole_focus,
        "review_center_focus_laplacian_var_64_below":a.review_center_focus,
        "severe_blur_requires_both_whole_and_center":True,"rna_or_survival_used":False,"clustering_ari_used":False}
    (p/f'neighborhood_qc_config_{a.phase}_private.json').write_text(json.dumps(config,indent=2))
    print(json.dumps({"phase":a.phase,"neighborhoods":len(x),"assessable":int(x.qc_assessable.sum()),
        "states":x.neighborhood_qc_state.value_counts().to_dict(),"whole_focus_q01":float(x.loc[x.qc_assessable,'focus_whole_laplacian_var_128'].quantile(.01)),
        "center_focus_q01":float(x.loc[x.qc_assessable,'focus_center_laplacian_var_64'].quantile(.01)),
        "auto_exclude":int(x.neighborhood_qc_state.eq('auto_exclude').sum()),
        "review":int(x.neighborhood_qc_state.eq('review').sum()),"severe_candidates":int(x.severe_blur_candidate.sum())},ensure_ascii=False))

if __name__=='__main__':main()
