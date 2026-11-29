#!/usr/bin/env python3
"""Create private paired 113-um raw-WSI examples for neighborhood focus review."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import openslide
from PIL import Image,ImageDraw

PATCH=113.0
SEED=20261129

def crop(path,mppx,mppy,cx,cy):
    s=openslide.OpenSlide(str(path)); mx=float(s.properties.get(openslide.PROPERTY_NAME_MPP_X,mppx));my=float(s.properties.get(openslide.PROPERTY_NAME_MPP_Y,mppy))
    down=np.asarray(s.level_downsamples,float);target=.25 if mx<.35 else .5;level=int(np.argmin(abs(mx*down-target)));actualx=mx*down[level];actualy=my*down[level]
    sw=max(32,int(round(PATCH/actualx)));sh=max(32,int(round(PATCH/actualy)));w=sw*actualx;h=sh*actualy
    left=min(max(0,cx-w/2),s.dimensions[0]*mx-w);top=min(max(0,cy-h/2),s.dimensions[1]*my-h)
    x0=int(left/mx);y0=int(top/my);rw=min(sw,max(1,int(np.ceil((s.dimensions[0]-x0)/down[level]))));rh=min(sh,max(1,int(np.ceil((s.dimensions[1]-y0)/down[level]))))
    im=s.read_region((x0,y0),level,(rw,rh)).convert('RGB').resize((320,320),Image.Resampling.LANCZOS);s.close();return im

def sheet(items,path,title):
    if not items:return
    cols=4;cw,ch=675,365;rows=int(np.ceil(len(items)/cols));out=Image.new('RGB',(cols*cw,rows*ch),'white');d=ImageDraw.Draw(out)
    for i,(im,label,color) in enumerate(items):
        x=(i%cols)*cw+8;y=(i//cols)*ch+32;marked=im.copy();ImageDraw.Draw(marked).rectangle((2,2,317,317),outline=color,width=7)
        out.paste(im,(x,y));out.paste(marked,(x+330,y));d.text((x,y-22),'Raw WSI crop',fill='black');d.text((x+330,y-22),'QC mark',fill=color);d.text((x,y+324),label[:92],fill='black')
    d.text((8,5),title,fill='black');path.parent.mkdir(parents=True,exist_ok=True);out.save(path,quality=93)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--source-root',type=Path,required=True);ap.add_argument('--diagnostic-root',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--phase',choices=['pilot','full'],default='pilot');a=ap.parse_args()
    p=a.out/'private';x=pd.read_parquet(p/f'neighborhood_wsi_qc_{a.phase}_private.parquet')
    lab=pd.read_parquet(a.diagnostic_root/'tables/baseline_medoid_labels_private.parquet')[['neighborhood_id','E3_adaptive_graph_CSV']]
    x=x.merge(lab,on='neighborhood_id',how='left',validate='one_to_one');m=pd.read_csv(a.source_root/'assembled/pilot_manifest.csv').set_index('slide_id');rng=np.random.default_rng(SEED)
    x['auto_severe_candidate']=x.qc_assessable&x.focus_whole_laplacian_var_128.lt(50)&x.focus_center_laplacian_var_64.lt(25)
    x['moderate_focus_candidate']=x.qc_assessable&x.focus_whole_laplacian_var_128.lt(100)&x.focus_center_laplacian_var_64.lt(50)
    classes={}
    severe=x[x.auto_severe_candidate].sort_values('focus_whole_laplacian_var_128')
    if len(severe):
        niche=severe[severe.E3_adaptive_graph_CSV.eq(15)]
        other=severe[~severe.E3_adaptive_graph_CSV.eq(15)]
        if a.phase=='full':
            niche=niche.drop_duplicates('slide_id').head(12)
            other=other.drop_duplicates('slide_id').head(12)
        classes['severe']=pd.concat([niche,other]).drop_duplicates('neighborhood_id')
    moderate=x[x.moderate_focus_candidate&~x.auto_severe_candidate].sort_values('focus_whole_laplacian_var_128').drop_duplicates('slide_id').head(8);classes['moderate']=moderate
    niche=x[x.E3_adaptive_graph_CSV.eq(15)].sort_values('prior_center_focus_laplacian_var_64').drop_duplicates('slide_id').head(8);classes['previous_niche15']=niche
    normal=x[x.qc_assessable&x.focus_whole_laplacian_var_128.between(x.focus_whole_laplacian_var_128.quantile(.4),x.focus_whole_laplacian_var_128.quantile(.6))]
    if len(normal): classes['normal']=normal.loc[rng.choice(normal.index.to_numpy(),size=min(8,len(normal)),replace=False)]
    colors={'severe':(205,45,55),'moderate':(235,160,35),'previous_niche15':(130,70,175),'normal':(30,145,85)}
    titles={'severe':'Strict low-focus threshold candidates','moderate':'Moderate low-focus candidates','previous_niche15':'Previous Niche 15 low-focus crops','normal':'Typical focus reference'}
    for key,frame in classes.items():
        items=[]
        for r in frame.itertuples(index=False):
            mr=m.loc[str(r.slide_id)];im=crop(mr.raw_path,mr.mpp_x,mr.mpp_y,r.center_x_um,r.center_y_um)
            label=f"{titles[key]} | whole={r.focus_whole_laplacian_var_128:.1f}; center={r.focus_center_laplacian_var_64:.1f}; prior={r.prior_center_focus_laplacian_var_64:.1f}; label={r.E3_adaptive_graph_CSV}"
            items.append((im,label,colors[key]))
        sheet(items,p/f'neighborhood_review_{key}_{a.phase}_private.jpg',titles[key])
    x.to_csv(p/f'neighborhood_wsi_qc_labels_{a.phase}_private.csv.gz',index=False,compression='gzip')

if __name__=='__main__':main()
