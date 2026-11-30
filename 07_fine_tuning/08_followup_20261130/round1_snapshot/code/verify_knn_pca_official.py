#!/usr/bin/env python3
"""Step13: official validation check of new PCA160 and PCA128 speed alternative. No test access."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'): os.environ[k]='2'
import argparse,sys,time,json
from pathlib import Path
import numpy as np,joblib
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix,precision_recall_fscore_support
from threadpoolctl import threadpool_limits
p=argparse.ArgumentParser();p.add_argument('--private',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();root=a.private.resolve();out=a.out.resolve();sys.path.insert(0,str(root/'kit'));import final_benchmark as f
log=out/'logs/KNN_official.jsonl';res=out/'results/KNN/STEP13';res.mkdir(parents=True,exist_ok=True)
def event(condition,status,**kw):
 d={'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'family':'KNN','step':'STEP13','condition':condition,'status':status,**kw};print(json.dumps(d),flush=True)
 with log.open('a') as q:q.write(json.dumps(d)+'\n')
with threadpool_limits(2):
 m=joblib.load(root/'knn/model.joblib');x=m._fit_X;y=m.classes_[m._y];assert x.shape==(113920,1108)
 off,wr=f.read_training();assert not any('test' in k.lower() for k in off);oy=off['y_val'].astype(int);assert len(oy)==19200
 event('official_features','START');t=time.perf_counter();v=np.concatenate([f.hybrid(off['X_val'][i:i+1024]) for i in range(0,len(oy),1024)]);event('official_features','COMPLETE',elapsed_s=time.perf_counter()-t)
 pca=PCA(n_components=512,svd_solver='covariance_eigh').fit(x);xt=pca.transform(x);vt=pca.transform(v)
 for d in (160,128):
  name=f'PCA{d}_official';event(name,'START');model=KNeighborsClassifier(n_neighbors=3,weights='distance',metric='euclidean',algorithm='brute',n_jobs=2).fit(np.ascontiguousarray(xt[:,:d]),y);t=time.perf_counter();p=model.predict(np.ascontiguousarray(vt[:,:d]));dur=time.perf_counter()-t;cm=confusion_matrix(oy,p,labels=np.arange(16));pr,rc,f1,sup=precision_recall_fscore_support(oy,p,labels=np.arange(16),zero_division=0);correct=int((p==oy).sum());r={'condition':name,'correct':correct,'n':len(oy),'accuracy':correct/len(oy),'macro_precision':float(pr.mean()),'macro_recall':float(rc.mean()),'macro_f1':float(f1.mean()),'official_gate':correct>=18837,'delta_vs_historical_baseline':correct-18856,'batched_predict_s':dur,'original_test_used':False,'professor_test_used':False,'automatic_adoption':False};(res/(name+'.json')).write_text(json.dumps(r,indent=2)+'\n');np.savetxt(res/(name+'_confusion_matrix.csv'),cm,fmt='%d',delimiter=',',header='0,1,2,3,4,5,6,7,8,9,A,B,C,D,E,F',comments='');event(name,'COMPLETE',**{k:v for k,v in r.items() if k!='condition'})
