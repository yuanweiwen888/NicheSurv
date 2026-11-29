#!/usr/bin/env python3
"""Read-only WSI header audit for dimensions, MPP, objective and integrity."""
import argparse
from pathlib import Path
import pandas as pd
import openslide

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--source-root',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
    manifest=pd.read_csv(a.source_root/'assembled/pilot_manifest.csv');rows=[]
    for r in manifest.itertuples(index=False):
        path=Path(str(r.raw_path));item={'slide_id':str(r.slide_id),'patient_id':str(r.patient_id),'file_exists':path.exists(),
            'file_size_bytes_observed':path.stat().st_size if path.exists() else 0,'file_size_bytes_manifest':int(r.file_size_bytes),
            'file_size_match':path.exists() and path.stat().st_size==int(r.file_size_bytes)}
        if path.exists():
            try:
                s=openslide.OpenSlide(str(path));p=s.properties;w,h=s.dimensions
                mx=p.get(openslide.PROPERTY_NAME_MPP_X);my=p.get(openslide.PROPERTY_NAME_MPP_Y);obj=p.get(openslide.PROPERTY_NAME_OBJECTIVE_POWER)
                item.update({'read_status':'ok','width_level0':int(w),'height_level0':int(h),
                    'dimension_match':int(w)==int(r.width_level0) and int(h)==int(r.height_level0),
                    'mpp_x_property':float(mx) if mx is not None else float('nan'),'mpp_y_property':float(my) if my is not None else float('nan'),
                    'mpp_x_property_present':mx is not None,'mpp_y_property_present':my is not None,
                    'mpp_x_manifest':float(r.mpp_x),'mpp_y_manifest':float(r.mpp_y),
                    'mpp_abs_delta_x':abs(float(mx)-float(r.mpp_x)) if mx is not None else float('nan'),
                    'mpp_abs_delta_y':abs(float(my)-float(r.mpp_y)) if my is not None else float('nan'),
                    'objective_power':float(obj) if obj is not None else float('nan'),'level_count':int(s.level_count)})
                s.close()
            except Exception as e:item.update({'read_status':'error','read_error':repr(e)})
        else:item['read_status']='missing'
        rows.append(item);print(f'header audit {len(rows)}/{len(manifest)}',flush=True)
    d=pd.DataFrame(rows);p=a.out/'private';p.mkdir(parents=True,exist_ok=True);d.to_csv(p/'wsi_header_audit_private.csv',index=False)
    print({'slides':len(d),'read_ok':int(d.read_status.eq('ok').sum()),'file_size_match':int(d.file_size_match.sum()),
        'dimension_match':int(d.get('dimension_match',pd.Series(dtype=bool)).fillna(False).sum()),
        'mpp_x_property_present':int(d.get('mpp_x_property_present',pd.Series(dtype=bool)).fillna(False).sum()),
        'mpp_y_property_present':int(d.get('mpp_y_property_present',pd.Series(dtype=bool)).fillna(False).sum()),
        'objective_power_counts':d.objective_power.value_counts(dropna=False).to_dict()})

if __name__=='__main__':main()
