#!/usr/bin/env python3
"""Build private raw-H&E contact sheets for pilot Tile-QC review."""
from __future__ import annotations
import argparse, math
from pathlib import Path
import numpy as np
import pandas as pd
import openslide
from PIL import Image, ImageDraw

TILE_UM=256.0

def crop(path, mppx, mppy, x_um, y_um, size_um=256.0):
    s=openslide.OpenSlide(str(path))
    ds=np.asarray(s.level_downsamples,float)
    level=int(np.argmin(np.abs(float(mppx)*ds-.5)))
    ax=float(mppx)*ds[level]; ay=float(mppy)*ds[level]
    sw=max(16,int(round(size_um/ax))); sh=max(16,int(round(size_um/ay)))
    x_um=min(max(0,x_um),s.dimensions[0]*float(mppx)-sw*ax)
    y_um=min(max(0,y_um),s.dimensions[1]*float(mppy)-sh*ay)
    x0=int(round(x_um/float(mppx))); y0=int(round(y_um/float(mppy)))
    rw=min(sw,max(1,int(math.ceil((s.dimensions[0]-x0)/ds[level]))))
    rh=min(sh,max(1,int(math.ceil((s.dimensions[1]-y0)/ds[level]))))
    im=s.read_region((x0,y0),level,(rw,rh)).convert('RGB').resize((300,300),Image.Resampling.LANCZOS)
    s.close(); return im

def pick(frame, score=None, ascending=False, n=6, seed=20261130):
    if frame.empty:return frame
    if score and score in frame:
        frame=frame.sort_values(score,ascending=ascending,na_position='last')
    frame=frame.drop_duplicates('slide_id')
    if len(frame)<n:
        extra=frame.drop(columns=[],errors='ignore')
        return extra.head(n)
    return frame.head(n)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--source-root',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--phase',default='pilot');a=ap.parse_args()
    p=a.out/'private'; d=pd.read_parquet(p/f'tile_metrics_{a.phase}_private.parquet')
    m=pd.read_csv(a.source_root/'assembled/pilot_manifest.csv').set_index('slide_id')
    d['stain_z']=d[['hematoxylin_robust_z','eosin_robust_z']].abs().max(axis=1)
    assess=d[d.qc_assessable].copy()
    sets={
      'typical':pick(assess[assess.state.eq('eligible')].sample(frac=1,random_state=20261130),n=6),
      'low_focus':pick(assess[assess.review_reasons.str.contains('blur',na=False)],'focus_laplacian_var',True),
      'stain':pick(assess[assess.review_reasons.str.contains('stain',na=False)],'stain_z',False),
      'foreign_color':pick(assess[assess.green_cyan_fraction.ge(.01)],'green_cyan_fraction',False),
      'bubble_or_lumen':pick(assess[assess.bubble_or_lumen_fraction.ge(.05)],'bubble_or_lumen_fraction',False),
      'exposure_dark':pick(assess[assess.review_reasons.str.contains('exposure',na=False)],'brightness_robust_z',False),
      'scan_stripe':pick(d[d.possible_tissue_fraction.ge(.02)&d.review_reasons.str.contains('scan stripe',na=False)],n=6),
      'strict_blur':pick(d[(d.focus_laplacian_var<50)&(d.fine_low_focus_fraction>=.75)&(d.fine_assessable_subtiles>=3)].sort_values('focus_laplacian_var'),n=24),
    }
    colors={'typical':(25,145,80),'low_focus':(220,60,50),'stain':(145,70,175),'foreign_color':(0,150,150),'bubble_or_lumen':(235,165,20),'exposure_dark':(220,120,20),'scan_stripe':(75,105,220),'strict_blur':(205,35,35)}
    priv=p; priv.mkdir(parents=True,exist_ok=True)
    for key, rows in sets.items():
        if rows.empty: continue
        cw,ch=640,370; sheet=Image.new('RGB',(cw*2,ch*len(rows)),'white'); draw=ImageDraw.Draw(sheet)
        for k,r in enumerate(rows.itertuples(index=False)):
            mr=m.loc[str(r.slide_id)]; im=crop(mr.raw_path,mr.mpp_x,mr.mpp_y,float(r.center_x_um)-128,float(r.center_y_um)-128)
            marked=im.copy(); ImageDraw.Draw(marked).rectangle((2,2,297,297),outline=colors[key],width=6)
            x,y=5,k*ch+30; sheet.paste(im,(x,y)); sheet.paste(marked,(x+315,y))
            draw.text((x,y-20),f'{key}: raw H&E',fill='black'); draw.text((x+315,y-20),'QC crop outline',fill=colors[key])
            label=(f"Tile {k+1} | focus={r.focus_laplacian_var:.1f}, z={r.focus_robust_z:.2f}, "
                   f"conf={r.confident_tissue_fraction:.2f}, stain-z={r.stain_z:.2f}, "
                   f"dark={r.dark_fraction:.2f}, green/cyan={r.green_cyan_fraction:.3f}, "
                   f"pale-hole={r.bubble_or_lumen_fraction:.2f}")
            draw.text((x,y+307),label[:110],fill=(30,30,30))
        sheet.save(priv/f'tile_review_{key}_{a.phase}_private.jpg',quality=94)
    print({k:len(v) for k,v in sets.items()})

if __name__=='__main__':main()
