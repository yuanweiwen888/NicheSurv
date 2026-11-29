#!/usr/bin/env python3
"""Make private raw-H&E/QC side-by-side review sheets from selected regions."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import openslide
from PIL import Image,ImageDraw

TILE=500.0
SEED=20261129

def crop_slide(path,mppx,mppy,x_um,y_um,width_um):
    s=openslide.OpenSlide(str(path))
    mppx=float(s.properties.get(openslide.PROPERTY_NAME_MPP_X,mppx)); mppy=float(s.properties.get(openslide.PROPERTY_NAME_MPP_Y,mppy))
    downs=np.asarray(s.level_downsamples,float); target=.25 if mppx<.35 else .5; level=int(np.argmin(np.abs(mppx*downs-target))); actual=mppx*downs[level]
    width_um=min(float(width_um),s.dimensions[0]*mppx); height_um=min(float(width_um),s.dimensions[1]*mppy)
    left_um=min(max(0.0,x_um-width_um/2),s.dimensions[0]*mppx-width_um)
    top_um=min(max(0.0,y_um-height_um/2),s.dimensions[1]*mppy-height_um)
    side_x=max(64,int(round(width_um/actual))); side_y=max(64,int(round(height_um/actual)))
    x=int(left_um/mppx); y=int(top_um/mppy)
    im=s.read_region((x,y),level,(side_x,side_y)).convert('RGB').resize((256,256),Image.Resampling.LANCZOS)
    s.close(); return im

def write_sheet(items,path,title):
    if not items: return
    cols=3; cellw,cellh=540,305; rows=int(np.ceil(len(items)/cols))
    sheet=Image.new('RGB',(cols*cellw,rows*cellh),(250,250,250)); d=ImageDraw.Draw(sheet)
    for i,(raw,label,color) in enumerate(items):
        x=(i%cols)*cellw+8; y=(i//cols)*cellh+32
        marked=raw.copy(); md=ImageDraw.Draw(marked); md.rectangle((2,2,253,253),outline=color,width=7)
        md.rectangle((8,8,247,247),outline=(255,255,255),width=2)
        sheet.paste(raw,(x,y)); sheet.paste(marked,(x+265,y))
        d.text((x,y-23),'Raw H&E',fill=(20,20,20)); d.text((x+265,y-23),'QC marking',fill=color)
        d.text((x,y+260),label[:75],fill=(20,20,20))
    d.text((8,5),title,fill=(20,20,20)); path.parent.mkdir(parents=True,exist_ok=True); sheet.save(path,quality=93)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--source-root',type=Path,required=True); ap.add_argument('--diagnostic-root',type=Path,required=True); ap.add_argument('--out',type=Path,required=True); ap.add_argument('--phase',choices=['pilot','full'],default='pilot'); a=ap.parse_args()
    p=a.out/'private'; reg=pd.read_parquet(p/f'region_quality_{a.phase}_private.parquet'); man=pd.read_csv(a.source_root/'assembled/pilot_manifest.csv').set_index('slide_id')
    reg['focus_z']=reg.focus_within_slide_robust_z
    rng=np.random.default_rng(SEED); selected={}
    measurable=reg.tile_tissue_fraction_hr.ge(.20)
    stain_z=pd.concat([reg.hematoxylin_within_slide_robust_z.abs(),reg.eosin_within_slide_robust_z.abs()],axis=1).max(axis=1).fillna(0)
    reg['focus_candidate']=measurable&reg.focus_z.le(-2.5)
    reg['stain_candidate']=measurable&stain_z.ge(4.5)
    fp=reg.focus_laplacian_var.groupby(reg.slide_id).rank(pct=True)*100
    reg['region_quality_score_0_100']=np.clip(fp.fillna(0)-8*np.clip(stain_z-2,0,3),0,100)
    typical=reg[(reg.region_state=='retain')&reg.focus_z.abs().lt(.6)&measurable].copy()
    if len(typical):
        ix=rng.choice(typical.index.to_numpy(),size=min(6,len(typical)),replace=False); selected['normal']=reg.loc[ix]
    low_signal=reg[reg.region_state.eq('low_signal_unassessed')]
    if len(low_signal):
        ix=rng.choice(low_signal.index.to_numpy(),size=min(6,len(low_signal)),replace=False); selected['low_signal']=reg.loc[ix]
    low=reg[reg.focus_candidate.fillna(False)&measurable&(reg.focus_z<=-2.5)].sort_values('focus_laplacian_var').drop_duplicates('slide_id').head(6); selected['low_focus']=low
    boundary=reg[reg.focus_z.between(-2.4,-1.2)&measurable].copy()
    if len(boundary):
        boundary=boundary.iloc[(boundary.focus_z+1.8).abs().argsort()[:min(6,len(boundary))]]
    selected['boundary']=boundary
    artifacts=reg[reg.stain_candidate.fillna(False)&measurable].assign(stain_z=stain_z).sort_values('stain_z',ascending=False).drop_duplicates('slide_id').head(6); selected['stain_fold']=artifacts
    dark=reg[measurable&reg.dark_tissue_fraction.ge(.90)].sort_values('dark_tissue_fraction',ascending=False).drop_duplicates('slide_id').head(6); selected['dark_morphology']=dark
    colors={'normal':(25,145,80),'low_signal':(70,130,220),'low_focus':(220,65,55),'boundary':(235,165,25),'stain_fold':(145,75,175),'dark_morphology':(95,65,165)}
    titles={'normal':'Random normal tissue','low_signal':'Low-signal tissue kept for review','low_focus':'Low-focus candidates','boundary':'Focus-boundary candidates','stain_fold':'Stain outlier candidates','dark_morphology':'Dark tissue descriptor; not an exclusion rule'}
    for category,frame in selected.items():
        items=[]
        for r in frame.itertuples(index=False):
            mr=man.loc[str(r.slide_id)]
            im=crop_slide(mr.raw_path,mr.mpp_x,mr.mpp_y,r.x0_um+TILE/2,r.y0_um+TILE/2,TILE)
            score=float(r.region_quality_score_0_100) if 'region_quality_score_0_100' in reg else float('nan')
            label=f"{titles[category]} | sharp={r.focus_laplacian_var:.1f}, z={r.focus_z:.2f}, score={score:.1f}"
            items.append((im,label,colors[category]))
        write_sheet(items,p/f'review_{category}_{a.phase}_private.jpg',titles[category])
    if a.phase in ('pilot','full'):
        src=a.diagnostic_root
        base=pd.read_parquet(src/'neighborhood_qc_metrics_private.parquet')
        labels=pd.read_parquet(src/'tables/baseline_medoid_labels_private.parquet')
        q=base.merge(labels[['neighborhood_id','E3_adaptive_graph_CSV']],on='neighborhood_id',validate='one_to_one')
        if a.phase=='pilot':
            pilot_ids=pd.read_csv(p/'pilot_selection.csv').slide_id.astype(str)
            q=q[q.slide_id.astype(str).isin(pilot_ids)]
        q=q[q.E3_adaptive_graph_CSV.eq(15)].copy(); q['grid_i']=(q.center_x_um/TILE).astype(int); q['grid_j']=(q.center_y_um/TILE).astype(int)
        q=q.merge(reg[['slide_id','grid_i','grid_j','region_state','focus_laplacian_var','focus_within_slide_robust_z']],on=['slide_id','grid_i','grid_j'],how='left',validate='many_to_one')
        q=q.sort_values('center_focus_laplacian_var_64')
        picks=pd.concat([q.head(4),q[q.region_state.eq('retain')].sample(n=min(4,int(q.region_state.eq('retain').sum())),random_state=SEED)]).drop_duplicates('neighborhood_id')
        items=[]
        state_color={'retain':(25,145,80),'review':(235,165,25),'auto_exclude':(220,65,55)}
        for r in picks.itertuples(index=False):
            mr=man.loc[str(r.slide_id)]; im=crop_slide(mr.raw_path,mr.mpp_x,mr.mpp_y,r.center_x_um,r.center_y_um,200)
            color=state_color.get(r.region_state,(110,110,110)); label=f"Niche15 | prior crop focus={r.center_focus_laplacian_var_64:.1f} | WSI QC={r.region_state}"
            items.append((im,label,color))
        write_sheet(items,p/f'niche15_raw_wsi_qc_review_{a.phase}_private.jpg','Previous Niche 15, raw WSI QC review')
        q.to_csv(p/f'niche15_wsi_qc_mapping_{a.phase}_private.csv.gz',index=False,compression='gzip')

if __name__=='__main__': main()
