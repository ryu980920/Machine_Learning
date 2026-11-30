#!/usr/bin/env python3
"""Inference for the 10 approved models. Never fit on evaluation images."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'): os.environ[k]='2'
import argparse, csv, hashlib, json, sys
from pathlib import Path
import numpy as np, joblib
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parent
LABELS='0123456789ABCDEF'

def digest(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def predict(family, raw, root=ROOT):
    root=Path(root).resolve(); spec=json.loads((root/'MODEL_MANIFEST.json').read_text())['models'][family]
    path=root/spec['checkpoint']; assert digest(path)==spec['sha256'], 'checkpoint hash mismatch'
    raw=np.asarray(raw); assert (raw.ndim==2 and raw.shape[1]==784) or (raw.ndim==3 and raw.shape[1:]==(28,28)), 'expected N x 784 or N x 28 x 28'
    assert len(raw)>0 and np.isfinite(raw).all() and raw.min()>=0 and raw.max()<=255
    raw=raw.reshape(-1,784)
    sys.path.insert(0,str(root/'feature_kit')); import final_benchmark as fb
    with threadpool_limits(2):
        if family in ('KNN_Combined','SVC_Combined'):
            from approved_inference import ApprovedPredictor
            p=ApprovedPredictor(family,path,fb).predict(raw)
        else:
            m=joblib.load(path); assert np.array_equal(m.classes_,np.arange(16))
            p=np.asarray([int(m.predict(fb.feature(family,img.reshape(1,784)))[0]) for img in raw],dtype=int)
    assert p.shape==(len(raw),) and np.isin(p,np.arange(16)).all()
    return p

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--family',required=True,choices=json.loads((ROOT/'MODEL_MANIFEST.json').read_text())['models']);ap.add_argument('--input',required=True,type=Path);ap.add_argument('--out',required=True,type=Path);a=ap.parse_args()
    if a.out.exists():raise FileExistsError(a.out)
    with np.load(a.input,allow_pickle=False) as z:
        x=z['X' if 'X' in z.files else 'img']; ids=z['sample_index'] if 'sample_index' in z.files else np.arange(len(x)); groups=z['collector_id'] if 'collector_id' in z.files else np.full(len(x),-1)
    assert len(ids)==len(groups)==len(x)
    p=predict(a.family,x);a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open('x',newline='',encoding='utf-8') as f:
        w=csv.writer(f);w.writerow(['collector','index','prediction','label_id']);w.writerows((int(c),int(i),LABELS[int(j)],int(j)) for c,i,j in zip(groups,ids,p))
    print(f'{a.family}: {len(p)} predictions -> {a.out}')
if __name__=='__main__':main()
