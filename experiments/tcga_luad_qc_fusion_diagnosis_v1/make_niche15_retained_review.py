#!/usr/bin/env python3
"""Make a private H&E contact sheet for moderate-QC survivors of old E3 Niche 15."""
import argparse, importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
import openslide

PALETTE={1:(225,49,56,220),2:(37,99,191,220),3:(38,160,92,220),4:(100,100,100,220),5:(244,136,49,220)}
TYPES={1:'Neoplastic',2:'Inflammatory',3:'Connective',4:'Dead',5:'Epithelial'}

def loadmod(p):
    s=importlib.util.spec_from_file_location('adaptive',p); m=importlib.util.module_from_spec(s); s.loader.exec_module(m); return m

def main():
    ap=argparse.ArgumentParser()
    for name in ['source-root','previous-out','out','script']: ap.add_argument('--'+name,required=True,type=Path)
    a=ap.parse_args(); m=loadmod(a.script)
    base,_,_,_=m.load_cohort(a.source_root,a.out/'baseline_labels_for_alignment_private.parquet',a.out/'full_patient_group_folds_reconstructed_private.json')
    base=base.reset_index(drop=True)
    q=pd.read_parquet(a.out/'neighborhood_qc_metrics_private.parquet').set_index('neighborhood_id').loc[base.neighborhood_id.astype(str)].reset_index()
    labs=pd.read_parquet(a.out/'tables/baseline_medoid_labels_private.parquet').set_index('neighborhood_id').loc[base.neighborhood_id.astype(str)]
    q['label']=labs.E3_adaptive_graph_CSV.to_numpy(int)
    pick=q[(q.label.eq(15))&q.keep_qc_moderate.fillna(False)].sort_values('center_focus_laplacian_var_64',ascending=False)
    pick=pick.drop_duplicates('patient_id').head(8)
    out=a.out/'representative_HnE'; out.mkdir(parents=True,exist_ok=True)
    manifest=pd.read_csv(a.source_root/'assembled/pilot_manifest.csv',usecols=['slide_id','raw_path'])
    slidepaths=dict(zip(manifest.slide_id.astype(str),manifest.raw_path.astype(str)))
    images=[]; rows=[]
    member_dir=a.source_root/'assembled/members'
    for slide_id,g in pick.groupby('slide_id',sort=False):
        sp=openslide.OpenSlide(slidepaths[str(slide_id)])
        matches=list(member_dir.glob(f'*{slide_id}*.parquet'))
        if not matches: continue
        cells=pd.read_parquet(matches[0]); cells['neighborhood_id']=cells.neighborhood_id.astype(str)
        for row in g.itertuples(index=False):
            wid=max(1,int(round(113/row.mpp_x))); hei=max(1,int(round(113/row.mpp_y)))
            x0=int(round(row.center_x_um/row.mpp_x-wid/2)); y0=int(round(row.center_y_um/row.mpp_y-hei/2))
            im=sp.read_region((x0,y0),0,(wid,hei)).convert('RGBA')
            d=ImageDraw.Draw(im,'RGBA'); cm=cells[cells.neighborhood_id.eq(str(row.neighborhood_id))]
            r=max(2,int(round(wid/220)))
            for c in cm.itertuples(index=False):
                px=int(round(wid/2+(float(c.x_um)-row.center_x_um)/row.mpp_x)); py=int(round(hei/2+(float(c.y_um)-row.center_y_um)/row.mpp_y))
                if 0<=px<wid and 0<=py<hei:
                    color=PALETTE.get(int(c.cell_type),(255,255,255,220)); d.ellipse((px-r,py-r,px+r,py+r),fill=color,outline=(255,255,255,230),width=1)
            bar=max(1,int(round(100/row.mpp_x))); d.line((wid-12-bar,hei-14,wid-12,hei-14),fill=(255,255,255,245),width=max(3,int(wid/90)))
            im=im.convert('RGB').resize((300,300),Image.Resampling.LANCZOS)
            images.append((im,int(row.cell_count_C),float(row.center_focus_laplacian_var_64),int(row.technical_flag_count_direct)))
            rows.append({'neighborhood_id':str(row.neighborhood_id),'patient_id':str(row.patient_id),'cell_count':int(row.cell_count_C),
                         'center_focus':float(row.center_focus_laplacian_var_64),'technical_flags':int(row.technical_flag_count_direct)})
        sp.close()
    if not images: raise RuntimeError('No moderate-QC survivor crops could be loaded')
    cw,ch=320,340; cols=4; nrow=(len(images)+cols-1)//cols
    sheet=Image.new('RGB',(cols*cw,nrow*ch),'white'); dr=ImageDraw.Draw(sheet)
    for i,(im,nc,focus,flags) in enumerate(images):
        x=(i%cols)*cw+10; y=(i//cols)*ch+8; sheet.paste(im,(x,y))
        dr.text((x,y+305),f'cells={nc} | center focus={focus:.1f} | flags={flags}',fill='black')
    sheet.save(out/'contact_sheet_previous_E3_Niche15_retained_moderate.jpg',quality=92)
    pd.DataFrame(rows).to_csv(a.out/'tables/niche15_retained_review_private.csv',index=False)
    print(f'saved {len(images)} moderate-QC retained Niche15 crops',flush=True)

if __name__=='__main__': main()
