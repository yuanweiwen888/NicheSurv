#!/usr/bin/env python3
"""Create an identifier-redacted contact sheet of per-WSI QC heatmaps."""
import argparse
from pathlib import Path
import math
import pandas as pd
from PIL import Image, ImageDraw

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);ap.add_argument('--phase',default='full');a=ap.parse_args()
    p=a.out/'private'; summary=pd.read_csv(p/f'wsi_quality_summary_{a.phase}_private.csv').sort_values('slide_id').reset_index(drop=True)
    cols=5; cw,ch=250,205; rows=math.ceil(len(summary)/cols)
    canvas=Image.new('RGB',(cols*cw,rows*ch),(250,250,250));d=ImageDraw.Draw(canvas)
    colors={'正常':(35,130,90),'需要复核':(225,150,25),'严重异常':(190,50,55)}
    labels={'正常':'NORMAL','需要复核':'REVIEW','严重异常':'SEVERE'}
    for i,r in summary.iterrows():
        path=p/'slide_overviews'/f'{r.slide_id}_qc.jpg'
        if not path.exists(): continue
        im=Image.open(path).convert('RGB');im.thumbnail((cw-12,ch-34),Image.Resampling.LANCZOS)
        x=(i%cols)*cw+6;y=(i//cols)*ch+24
        canvas.paste(im,(x,y));
        status=getattr(r,'wsi_qc_status','')
        rowz=float(getattr(r,'row_band_peak_robust_z',0) or 0);colz=float(getattr(r,'col_band_peak_robust_z',0) or 0)
        d.text((x,y-18),f'WSI {i+1:03d} | {labels.get(status,status)} | bands R{rowz:.1f}/C{colz:.1f}',fill=colors.get(status,(60,60,60)))
        d.rectangle((x,y,x+im.width-1,y+im.height-1),outline=colors.get(status,(60,60,60)),width=2)
    out=p/f'wsi_overview_contact_{a.phase}_private.jpg';canvas.save(out,quality=90);print(out)

if __name__=='__main__':main()
