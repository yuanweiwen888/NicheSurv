#!/usr/bin/env python3
"""Create cohort-only QC summaries and figures; never export slide identifiers."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

STATES=["background","eligible","review","exclude"]
LABELS={"background":"Background","eligible":"Eligible","review":"Review","exclude":"Exclude candidate"}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--out-root',type=Path,required=True); ap.add_argument('--phase',choices=['pilot','full'],required=True)
    ap.add_argument('--review-fraction',type=float,default=.05); ap.add_argument('--severe-exclude-fraction',type=float,default=.20)
    a=ap.parse_args(); priv=a.out_root/'private'; pub=a.out_root/'public'; pub.mkdir(parents=True,exist_ok=True)
    slides=pd.read_csv(priv/f'wsi_tile_summary_{a.phase}_private.csv')
    tiles=pd.read_parquet(priv/f'tile_metrics_{a.phase}_private.parquet')
    conf_area=tiles.confident_tissue_fraction*tiles.tile_area_mm2
    poss_area=tiles.possible_tissue_fraction*tiles.tile_area_mm2
    tiles=tiles.assign(confident_area_mm2=conf_area,possible_area_mm2=poss_area)
    counts=tiles.state.value_counts().reindex(STATES,fill_value=0)
    area=tiles.groupby('state').agg(tiles=('state','size'),confident_area_mm2=('confident_area_mm2','sum'),possible_area_mm2=('possible_area_mm2','sum')).reindex(STATES,fill_value=0)
    total_conf=float(tiles.confident_area_mm2.sum()); total_possible=float(tiles.possible_area_mm2.sum())
    slides['review_confident_fraction']=slides.review_confident_area_mm2/slides.confident_tissue_area_mm2.replace(0,np.nan)
    slides['exclude_confident_fraction']=slides.excluded_confident_area_mm2/slides.confident_tissue_area_mm2.replace(0,np.nan)
    slides['wsi_qc_status']=np.select([slides.read_status.ne('ok'),slides.exclude_confident_fraction.ge(a.severe_exclude_fraction),slides.review_confident_fraction.ge(a.review_fraction)],['严重异常','严重异常','需要复核'],default='正常')
    slides.to_csv(priv/f'wsi_tile_summary_with_status_{a.phase}_private.csv',index=False)
    status=slides.wsi_qc_status.value_counts().reindex(['正常','需要复核','严重异常'],fill_value=0)
    reason_patterns={
      'blur':'blur','stain':'stain outlier','foreign_color':'foreign color',
      'clear_hole':'bubble or clear lumen','exposure':'exposure',
      'fold_dark':'fold, dense tissue, or over-stain','scan_stripe':'scan stripe'}
    reasons={k:int(tiles.review_reasons.str.contains(v,case=False,na=False).sum()) for k,v in reason_patterns.items()}
    # This JSON and all figures contain aggregate totals only.
    aggregate={"phase":a.phase,"n_wsis":int(len(slides)),"readable_wsis":int(slides.read_status.eq('ok').sum()),
       "wsi_status_counts":{str(k):int(v) for k,v in status.items()},"n_tiles":int(len(tiles)),
       "tile_state_counts":{str(k):int(v) for k,v in counts.items()},
       "tile_state_fraction":{str(k):float(v/len(tiles)) for k,v in counts.items()},
       "confident_tissue_area_mm2":total_conf,"possible_tissue_area_mm2":total_possible,
       "area_by_state_mm2":{str(k):{"confident":float(area.loc[k,'confident_area_mm2']),"possible":float(area.loc[k,'possible_area_mm2'])} for k in STATES},
       "eligible_confident_area_fraction":float(area.loc['eligible','confident_area_mm2']/total_conf) if total_conf else None,
       "review_confident_area_fraction":float(area.loc['review','confident_area_mm2']/total_conf) if total_conf else None,
       "exclude_confident_area_fraction":float(area.loc['exclude','confident_area_mm2']/total_conf) if total_conf else None,
       "overlapping_review_reason_tile_counts":reasons,
       "possible_scan_stripe_wsis":int(slides.get('possible_scan_stripe',pd.Series(False,index=slides.index)).fillna(False).sum()),
       "review_fraction_threshold":a.review_fraction,"severe_exclude_area_fraction_threshold":a.severe_exclude_fraction}
    (pub/f'cohort_aggregate_{a.phase}.json').write_text(json.dumps(aggregate,ensure_ascii=False,indent=2))
    colors={'background':'#d9dde5','eligible':'#49a77b','review':'#e8a23a','exclude':'#cf4b4b'}
    fig,ax=plt.subplots(figsize=(8,5)); vals=[int(counts[k]) for k in STATES]
    ax.bar([LABELS[k] for k in STATES],vals,color=[colors[k] for k in STATES]); ax.set_ylabel('Tiles'); ax.set_title(f'{len(slides)} WSIs: 256 μm tile QC')
    for i,v in enumerate(vals):
        pct = 100 * v / max(1, len(tiles))
        pct_label = f'{pct:.2f}%' if pct < 1 else f'{pct:.1f}%'
        ax.text(i,v+max(vals)*.015,f'{v:,}\n{pct_label}',ha='center',va='bottom',fontsize=9)
    ax.spines[['top','right']].set_visible(False); fig.tight_layout(); fig.savefig(pub/f'tile_class_distribution_{a.phase}.png',dpi=180); plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4.8)); y=[int(status[x]) for x in ['正常','需要复核','严重异常']]
    bars=ax.bar(['Pass','Review','Severe'],y,color=['#49a77b','#e8a23a','#cf4b4b'])
    ax.set_ylabel('WSIs'); ax.set_title(f'{len(slides)} WSI file and QC status')
    for b,v in zip(bars,y): ax.text(b.get_x()+b.get_width()/2,v+.2,str(v),ha='center')
    ax.spines[['top','right']].set_visible(False); fig.tight_layout(); fig.savefig(pub/f'wsi_status_{a.phase}.png',dpi=180); plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,5)); order=['eligible','review','exclude']
    vals=[float(area.loc[k,'confident_area_mm2']) for k in order]; total=sum(vals)
    left=0
    small_segments=[]
    for k,v in zip(order,vals):
        ax.barh(['高置信组织面积'],[v],left=left,color=colors[k],label=LABELS[k]);
        if v>0 and v/max(total,1e-9)>=.08:
            ax.text(left+v/2,0,f'{v:,.1f} mm²\n{v/max(total,1e-9):.1%}',ha='center',va='center',fontsize=9,color='white' if k=='eligible' else '#222')
        elif v>0:
            small_segments.append(f"{LABELS[k]}: {v:,.1f} mm² ({v/max(total,1e-9):.2%})")
        left+=v
    ax.set_xlabel('mm²'); ax.set_title('High-confidence tissue area by tile decision'); ax.set_xlim(0,total*1.42 if total else 1)
    if small_segments: ax.text(total*1.03,0,'\n'.join(small_segments),ha='left',va='center',fontsize=9)
    ax.legend(frameon=False,ncol=3,loc='lower center',bbox_to_anchor=(.5,-.38)); ax.spines[['top','right','left']].set_visible(False); ax.set_yticks([]); fig.tight_layout(); fig.savefig(pub/f'tissue_area_retention_{a.phase}.png',dpi=180,bbox_inches='tight'); plt.close(fig)
    print(json.dumps({"phase":a.phase,"wsis":len(slides),"tile_rows":len(tiles),"state_counts":{k:int(v) for k,v in counts.items()},"wsi_status":{k:int(v) for k,v in status.items()}},ensure_ascii=False))

if __name__=='__main__':main()
