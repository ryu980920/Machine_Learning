#!/usr/bin/env python3
"""Matched end-to-end batch-one KNN benchmark on all 1280 dev images, 5 passes.
Alternates models per image; counts each call, retains progress and mismatch check.
Separate affinity, concurrent SVC workload disclosed; no test access.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='2'
import argparse,sys,time,json,csv,hashlib,platform
from pathlib import Path
import numpy as np,joblib
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier
from threadpoolctl import threadpool_limits
p=argparse.ArgumentParser();p.add_argument('--private',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();root=a.private.resolve();out=a.out.resolve();sys.path.insert(0,str(root/'kit'));import final_benchmark as f
log=out/'logs/KNN_matched_timing.jsonl';d=out/'results/KNN/STEP13/matched_batch1';d.mkdir(parents=True,exist_ok=True)
def ev(status,**kw):
 z={'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'family':'KNN','step':'STEP13','condition':'matched_batch1','status':status,**kw};print(json.dumps(z),flush=True)
 with log.open('a') as s:s.write(json.dumps(z)+'\n')
with threadpool_limits(2):
 m=joblib.load(root/'knn/model.joblib');x=m._fit_X;y=m.classes_[m._y];assert x.shape==(113920,1108)
 z=np.load(root/'kit/handmade_validation_1280.npz',allow_pickle=False);raw=z['X'].reshape(-1,784);vy=z['y'];assert len(raw)==1280
 ev('START',n=1280,repeats=5,threads=2,affinity=sorted(os.sched_getaffinity(0)),concurrent_svc_possible=True,method='native sklearn predict, end-to-end feature extraction; rotating model order per sample',environment=f.environment())
 pca=PCA(n_components=512,svd_solver='covariance_eigh').fit(x);xt=pca.transform(x);models={'baseline':m};trans={'baseline':f.hybrid}
 for dim in [128,160]:
  name=f'PCA{dim}';models[name]=KNeighborsClassifier(n_neighbors=3,weights='distance',metric='euclidean',algorithm='brute',n_jobs=2).fit(np.ascontiguousarray(xt[:,:dim]),y);trans[name]=lambda a,dim=dim:np.ascontiguousarray(pca.transform(f.hybrid(a))[:,:dim])
 del xt
 names=list(models);expected={name:np.load(root/('KNN_STEP00_frozen_checkpoint_pred.npy' if name=='baseline' else 'KNN_STEP01_PCA128_pred.npy' if name=='PCA128' else 'KNN_STEP02_PCA160_pred.npy')) for name in names}
 for i in range(16):
  for name in names:models[name].predict(trans[name](raw[i:i+1]))
 ev('WARMUP_COMPLETE',warmup_per_model=16)
 alltimes={name:[] for name in names};wrong={name:0 for name in names};n=0
 with (d/'block_timing.csv').open('w') as fp:
  w=csv.writer(fp);w.writerow(['repeat','block_end','model','n','mean_ms','mismatches']);fp.flush()
  for rep in range(5):
   per={name:[] for name in names};start=time.perf_counter()
   for i,img in enumerate(raw):
    order=names[(i+rep)%3:]+names[:(i+rep)%3]
    for name in order:
     t=time.perf_counter_ns();pred=models[name].predict(trans[name](img.reshape(1,-1)))[0];ms=(time.perf_counter_ns()-t)/1e6;per[name].append(ms);wrong[name]+=int(pred!=expected[name][i])
    if (i+1)%64==0:
     for name in names:w.writerow([rep+1,i+1,name,64,float(np.mean(per[name][-64:])),wrong[name]])
     fp.flush();ev('PROGRESS',repeat=rep+1,images=i+1,mean_ms={name:float(np.mean(per[name])) for name in names},mismatches=wrong.copy())
   for name in names:alltimes[name].append(float(np.mean(per[name])))
   ev('PASS_COMPLETE',repeat=rep+1,n=1280,mean_ms={name:alltimes[name][-1] for name in names},mismatches=wrong.copy(),wall_s=time.perf_counter()-start)
   (d/'pass_summary.json').write_text(json.dumps({'n_per_repeat':1280,'completed_repeats':rep+1,'mean_ms_by_repeat':alltimes,'mismatches':wrong,'concurrent_svc_possible':True},indent=2)+'\n')
 assert not any(wrong.values()),wrong
 met={'n':1280,'repeats':5,'batch':1,'mean_ms_by_repeat':alltimes,'mean_ms':{name:float(np.mean(vals)) for name,vals in alltimes.items()},'mismatches':wrong,'concurrent_svc_possible':True,'formal_count_complete':True,'isolated_workload':False,'original_test_used':False,'professor_test_used':False};(d/'metrics.json').write_text(json.dumps(met,indent=2)+'\n');ev('COMPLETE',**met)
