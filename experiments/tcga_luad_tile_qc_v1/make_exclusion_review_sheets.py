#!/usr/bin/env python3
"""Create private high-resolution pages for every automatic blur candidate."""
from __future__ import annotations
import argparse, math
from pathlib import Path
import numpy as np
import pandas as pd
import openslide
from PIL import Image, ImageDraw


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--source-root',type=Path,required=True)
    ap.add_argument('--in-root',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--per-page',type=int,default=20)
    a=ap.parse_args(); a.out.mkdir(parents=True,exist_ok=True)
    p=a.in_root/'private'
    d=pd.read_parquet(p/'tile_metrics_full_private.parquet')
    rows=d[d.state.eq('exclude')].sort_values('focus_laplacian_var').reset_index(drop=True)
    manifest=pd.read_csv(a.source_root/'assembled/pilot_manifest.csv').set_index('slide_id')
    summaries=pd.read_csv(p/'wsi_tile_summary_with_status_full_private.csv').set_index('slide_id')
    slides={}; images=[]
    for i,r in enumerate(rows.itertuples(index=False),1):
        sid=str(r.slide_id); meta=manifest.loc[sid]; mppx=float(summaries.loc[sid,'mpp_x']); mppy=float(summaries.loc[sid,'mpp_y'])
        slide=slides.get(sid)
        if slide is None:
            slide=openslide.OpenSlide(str(meta.raw_path)); slides[sid]=slide
        downs=np.asarray(slide.level_downsamples,float); level=int(np.argmin(np.abs(mppx*downs-.5)));
        ax=mppx*downs[level]; ay=mppy*downs[level]
        sw=max(16,int(round(256/ax))); sh=max(16,int(round(256/ay)))
        x_um=min(max(0,float(r.x0_um)),slide.dimensions[0]*mppx-sw*ax)
        y_um=min(max(0,float(r.y0_um)),slide.dimensions[1]*mppy-sh*ay)
        x0=int(round(x_um/mppx)); y0=int(round(y_um/mppy))
        rw=min(sw,max(1,int(math.ceil((slide.dimensions[0]-x0)/downs[level]))))
        rh=min(sh,max(1,int(math.ceil((slide.dimensions[1]-y0)/downs[level]))))
        im=slide.read_region((x0,y0),level,(rw,rh)).convert('RGB').resize((300,300),Image.Resampling.LANCZOS)
        marked=im.copy(); ImageDraw.Draw(marked).rectangle((2,2,297,297),outline=(205,35,35),width=6)
        images.append((i,im,marked,float(r.focus_laplacian_var),float(r.focus_robust_z),
                       float(r.confident_tissue_fraction),float(r.fine_low_focus_fraction),int(r.fine_assessable_subtiles)))
    for s in slides.values(): s.close()
    cw,ch=640,370
    for page,start in enumerate(range(0,len(images),a.per_page),1):
        batch=images[start:start+a.per_page]
        sheet=Image.new('RGB',(cw,ch*len(batch)),'white'); draw=ImageDraw.Draw(sheet)
        for k,(idx,im,marked,focus,z,conf,low,nfine) in enumerate(batch):
            x,y=5,k*ch+30; sheet.paste(im,(x,y)); sheet.paste(marked,(x+315,y))
            draw.text((x,y-20),f'Candidate {idx}/{len(images)}: raw H&E',fill='black')
            draw.text((x+315,y-20),'QC crop outline',fill=(205,35,35))
            label=f'focus={focus:.1f}, z={z:.2f}, conf={conf:.2f}, fine-low={low:.2f}, fine-n={nfine}'
            draw.text((x,y+307),label,fill=(30,30,30))
        sheet.save(a.out/f'strict_blur_candidates_{page:02d}.jpg',quality=94)
    print({'candidate_tiles':len(images),'pages':math.ceil(len(images)/a.per_page) if images else 0})


if __name__=='__main__': main()
