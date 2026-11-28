#!/usr/bin/env python3
"""Reconstruct the exact prior 100-patient folds from its validation output."""
import argparse, json
from pathlib import Path
import pandas as pd

ap=argparse.ArgumentParser()
ap.add_argument('--previous-out',required=True,type=Path)
ap.add_argument('--qc-table',required=True,type=Path)
ap.add_argument('--out',required=True,type=Path)
a=ap.parse_args()
pred=pd.read_parquet(a.previous_out/'tables/cv_predictions_private.parquet',columns=['fold','neighborhood_id','patient_id'])
pred=pred.drop_duplicates(['fold','neighborhood_id','patient_id'])
cohort=pd.read_parquet(a.qc_table,columns=['neighborhood_id','patient_id'])
if cohort.neighborhood_id.duplicated().any(): raise ValueError('QC neighborhood IDs are not unique')
if set(pred.neighborhood_id.astype(str)) != set(cohort.neighborhood_id.astype(str)):
    raise ValueError('Previous CV predictions do not cover the full baseline neighborhood cohort')
patients=set(cohort.patient_id.astype(str))
folds=[]; seen=[]
for fold,g in pred.groupby('fold',sort=True):
    val=sorted(g.patient_id.astype(str).unique())
    train=sorted(patients-set(val))
    seen.extend(val)
    val_rows=int(cohort.patient_id.astype(str).isin(val).sum())
    folds.append({'fold':int(fold),'train_patients':train,'validation_patients':val,
                  'train_rows':int(len(cohort)-val_rows),'validation_rows':val_rows,
                  'reconstructed_from':'previous cv_predictions_private.parquet unique validation patients'})
if len(folds)!=5 or len(seen)!=len(patients) or len(set(seen))!=len(patients):
    raise ValueError(f'Invalid fold reconstruction: folds={len(folds)} patients={len(patients)} validation_assignments={len(seen)}')
a.out.parent.mkdir(parents=True,exist_ok=True)
a.out.write_text(json.dumps(folds,indent=2,ensure_ascii=False))
print(json.dumps({'folds':len(folds),'patients':len(patients),'patients_per_fold':[len(f['validation_patients']) for f in folds],
                  'validation_rows':[f['validation_rows'] for f in folds],'out':str(a.out)},ensure_ascii=False))
