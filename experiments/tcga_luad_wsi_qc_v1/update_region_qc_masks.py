#!/usr/bin/env python3
"""Synchronize derived dark/fold review candidates into private region masks."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image,ImageDraw

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);ap.add_argument('--phase',default='full');a=ap.parse_args()
    p=a.out/'private';regions=pd.read_parquet(p/f'region_quality_derived_{a.phase}_private.parquet')
    for sid,g in regions.groupby('slide_id',sort=False):
        maskpath=p/'region_masks'/f'{sid}.npz'
        with np.load(maskpath,allow_pickle=False) as z: data={k:z[k] for k in z.files}
        labels=data['labels'].copy(); dark=np.zeros_like(labels,dtype=bool)
        for r in g.itertuples(index=False):
            if bool(r.possible_fold_or_dark_candidate):dark[int(r.grid_j),int(r.grid_i)]=True
        labels[dark&(labels!=3)]=2;data['labels']=labels;data['possible_fold_or_dark_mask']=dark
        np.savez_compressed(maskpath,**data)
        imgpath=p/'slide_overviews'/f'{sid}_qc.jpg'
        im=Image.open(imgpath).convert('RGBA');overlay=Image.new('RGBA',im.size,(0,0,0,0));d=ImageDraw.Draw(overlay)
        width_um=float(data['width_level0'])*float(data['mpp_x']);height_um=float(data['height_level0'])*float(data['mpp_y']);tile=float(data['tile_um'])
        for r in g.itertuples(index=False):
            if not bool(r.possible_fold_or_dark_candidate):continue
            x0=int(r.grid_i*tile/width_um*im.width);y0=int(r.grid_j*tile/height_um*im.height)
            x1=int(min((r.grid_i+1)*tile,width_um)/width_um*im.width);y1=int(min((r.grid_j+1)*tile,height_um)/height_um*im.height)
            d.rectangle((x0,y0,x1,y1),fill=(145,65,175,75),outline=(145,65,175,210),width=2)
        im=Image.alpha_composite(im,overlay).convert('RGB');im.save(imgpath,quality=90)
    print(f'updated {regions.slide_id.nunique()} private region masks')

if __name__=='__main__':main()
