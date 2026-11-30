#!/usr/bin/env python3
"""FT3 KNN: fixed partial-whitening and target-only adaptive rule screens.
All decisions compare with the previous full-development PCA160 candidate.
Do not use independent tests. No automatic adoption.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='2'
import argparse,sys,time,json,csv,traceback
from pathlib import Path
import numpy as np,joblib
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix,precision_recall_fscore_support
from threadpoolctl import threadpool_limits
p=argparse.ArgumentParser();p.add_argument('--private',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();root=a.private;out=a.out;(out/'logs').mkdir(parents=True,exist_ok=True);(out/'results').mkdir(exist_ok=True)
L='0123456789ABCDEF';T=[11,12,13]
def ev(name,status,**kw):
 z={'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'family':'KNN','stage':'FT3','condition':name,'status':status,**kw};print(json.dumps(z,default=str),flush=True)
 with (out/'logs/knn_remedies.jsonl').open('a') as q:q.write(json.dumps(z,default=str)+'\n');q.flush();os.fsync(q.fileno())
def met(y,p):
 pp,rr,ff,s=precision_recall_fscore_support(y,p,labels=np.arange(16),zero_division=0);cm=confusion_matrix(y,p,labels=np.arange(16));return {'correct':int(np.trace(cm)),'accuracy':float(np.mean(y==p)),'macro_precision':float(pp.mean()),'macro_recall':float(rr.mean()),'macro_f1':float(ff.mean()),'class_correct':dict(zip(L,np.diag(cm).tolist())),'target_correct':int(np.diag(cm)[T].sum())},cm,np.c_[pp,rr,ff,s]
def scores(d,labels,k):
 d=d[:,:k];w=np.divide(1,d,out=np.zeros_like(d),where=d!=0);zero=(d==0).any(axis=1);w[zero]=(d[zero]==0);s=np.zeros((len(d),16));np.add.at(s,(np.arange(len(d))[:,None],labels[:,:k]),w);return s
def model(x,y):return KNeighborsClassifier(n_neighbors=3,weights='distance',metric='euclidean',algorithm='brute',n_jobs=2).fit(np.ascontiguousarray(x),y)
def run():
 m=joblib.load(root/'knn/model.joblib');x=m._fit_X;y=m.classes_[m._y];v=np.load(root/'dev_features.npy');vy=np.load(root/'kit/handmade_validation_1280.npz')['y'].astype(int);base=np.load(root/'KNN_STEP00_frozen_checkpoint_pred.npy');assert (base==vy).sum()==1182 and x.shape==(113920,1108)
 ev('protocol','START',seed=42,threads=2,conditions=['PCA160 alpha=.10/.25/.50','PCA160 targeted adaptive threshold=.55/.65/.75 k=5/7'],original_test_used=False,professor_test_used=False)
 t=time.perf_counter();pc=PCA(n_components=512,svd_solver='covariance_eigh').fit(x);xt=np.ascontiguousarray(pc.transform(x)[:,:160]);vt=np.ascontiguousarray(pc.transform(v)[:,:160]);ev('PCA160','FEATURES_READY',elapsed_s=time.perf_counter()-t)
 del x,m
 base160=np.load(root/'KNN_STEP02_PCA160_pred.npy');m160=model(xt,y);assert np.array_equal(m160.predict(vt),base160)
 b,_,_=met(vy,base160);ev('PCA160','REPRODUCED',metrics=b)
 passed=[]
 def record(name,pred,params,elapsed):
  z,cm,pcsv=met(vy,pred);gate=z['correct']>b['correct'] and z['macro_precision']>=b['macro_precision'] and z['macro_f1']>b['macro_f1'] and z['target_correct']>b['target_correct'] and all(z['class_correct'][c]>=b['class_correct'][c]-2 for c in '086')
  z.update(condition=name,scope='FULL_DEV',params=params,elapsed_s=elapsed,gate_vs_PCA160=gate,baseline='PCA160',corrected=int(((base160!=vy)&(pred==vy)).sum()),regressed=int(((base160==vy)&(pred!=vy)).sum()),official_status='pending' if gate else 'not run: development gate failed',seed=42,threads=2,training_rows=len(y),original_test_used=False,professor_test_used=False,automatic_adoption=False)
  d=out/'results'/name;d.mkdir(exist_ok=True);(d/'metrics.json').write_text(json.dumps(z,indent=2)+'\n');np.savetxt(d/'confusion_matrix.csv',cm,fmt='%d',delimiter=',',header=','.join(L),comments='')
  with (d/'per_class.csv').open('w') as q:w=csv.writer(q);w.writerow(['class','precision','recall','f1','support']);w.writerows([[c,*r] for c,r in zip(L,pcsv)])
  ev(name,'COMPLETE',metrics=z)
  if gate:passed.append(name)
 for alpha in [.1,.25,.5]:
  name=f'FT3-KNN-WHITEN-{alpha}';ev(name,'START',alpha=alpha)
  try:
   t=time.perf_counter();w=np.maximum(pc.explained_variance_[:160],1e-10)**(-alpha/2);mm=model(xt*w,y);pr=mm.predict(np.ascontiguousarray(vt*w));record(name,pr,{'alpha':alpha,'dims':160},time.perf_counter()-t);del mm
  except Exception as e:ev(name,'ERROR',error=repr(e),traceback=traceback.format_exc())
 t=time.perf_counter();d,i=m160.kneighbors(vt,n_neighbors=7);labels=y[i];s3=scores(d,labels,3);p3=s3.argmax(1);assert np.array_equal(p3,base160);conf=s3.max(1)/np.maximum(s3.sum(1),1e-12);dur=time.perf_counter()-t
 for threshold in [.55,.65,.75]:
  for k in [5,7]:
   name=f'FT3-KNN-ADAPT-{threshold}-K{k}';ev(name,'START',threshold=threshold,k=k)
   q=scores(d,labels,k).argmax(1);mask=(conf<threshold)&(np.isin(p3,T)|np.isin(q,T));pred=p3.copy();pred[mask]=q[mask];record(name,pred,{'threshold':threshold,'k':k,'affected':int(mask.sum()),'target_related_only':True},dur)
 ev('protocol','DEV_COMPLETE',passed=passed,official_pending=len(passed))
if __name__=='__main__':
 with threadpool_limits(2):run()
