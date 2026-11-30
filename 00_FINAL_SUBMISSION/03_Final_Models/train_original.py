#!/usr/bin/env python3
"""Refit an unchanged recipe into a new directory. This is NOT approved-byte replacement."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='2'
import argparse,sys,shutil,tempfile,json
from pathlib import Path
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parent
NAMES=['MLP_Normal','MLP_Combined','SVC_Normal','SVC_Combined','KNN_Normal','KNN_Combined','HGB_Normal','HGB_Combined','ExtraTrees_Normal','ExtraTrees_Combined']
p=argparse.ArgumentParser();p.add_argument('--family',choices=NAMES,required=True);p.add_argument('--development',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
out=a.out.resolve();out.mkdir(parents=True,exist_ok=False)
with tempfile.TemporaryDirectory() as d:
 r=Path(d)/'feature_kit';shutil.copytree(ROOT/'feature_kit',r,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
 dev=r/'development';dev.mkdir()
 for f in ['official_development_only.npz','handmade_training_only.npz','source_audit.json']:shutil.copy2(a.development/f,dev/f)
 sys.path.insert(0,str(r));import final_benchmark as fb
 with threadpool_limits(2):fb.train_one(a.family,out)
