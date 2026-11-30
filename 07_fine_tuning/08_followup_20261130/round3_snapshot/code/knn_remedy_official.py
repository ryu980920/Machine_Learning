#!/usr/bin/env python3
"""Apply original approved KNN guardrails to all FT3 development conditions.
Official data: 19200 validation rows only. No independent test; exact sklearn neighbors.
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
p=argparse.ArgumentParser();p.add_argument('--private',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();root=a.private;out=a.out
sys.path.insert(0,str(root/'kit'));import final_benchmark as f
L='0123456789ABCDEF';T=[11,12,13]
def ev(name,status,**kw):
 z={'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'family':'KNN','stage':'FT3','condition':name,'status':status,**kw};print(json.dumps(z,default=str),flush=True)
 with (out/'logs/knn_remedy_official.jsonl').open('a') as q:q.write(json.dumps(z,default=str)+'\n');q.flush();os.fsync(q.fileno())
def met(y,p):
 pp,rr,ff,s=precision_recall_fscore_support(y,p,labels=np.arange(16),zero_division=0);cm=confusion_matrix(y,p,labels=np.arange(16));return {'correct':int(np.trace(cm)),'accuracy':float(np.mean(y==p)),'macro_precision':float(pp.mean()),'macro_recall':float(rr.mean()),'macro_f1':float(ff.mean()),'class_correct':dict(zip(L,np.diag(cm).tolist())),'target_correct':int(np.diag(cm)[T].sum())},cm,np.c_[pp,rr,ff,s]
def scores(d,labels,k):
 d=d[:,:k];w=np.divide(1,d,out=np.zeros_like(d),where=d!=0);zero=(d==0).any(axis=1);w[zero]=(d[zero]==0);s=np.zeros((len(d),16));np.add.at(s,(np.arange(len(d))[:,None],labels[:,:k]),w);return s
def model(x,y):return KNeighborsClassifier(n_neighbors=3,weights='distance',metric='euclidean',algorithm='brute',n_jobs=2).fit(np.ascontiguousarray(x),y)
def run():
 vy=np.load(root/'kit/handmade_validation_1280.npz')['y'].astype(int);base=np.load(root/'KNN_STEP00_frozen_checkpoint_pred.npy');b,_,_=met(vy,base);assert b['correct']==1182 and b['target_correct']==203
 candidates=[]
 for file in sorted((out/'results').glob('*/metrics.json')):
  z=json.loads(file.read_text());gate=z['correct']>b['correct'] and z['macro_precision']>=b['macro_precision'] and z['macro_f1']>b['macro_f1'] and z['target_correct']>b['target_correct'] and all(z['class_correct'][c]>=b['class_correct'][c]-2 for c in '086');z.update(original_baseline_gate=gate,official_status='pending' if gate else 'not run: original development gate failed');file.write_text(json.dumps(z,indent=2)+'\n')
  if gate:candidates.append((file,z))
 ev('protocol','START',candidates=[z['condition'] for _,z in candidates],official_n=19200,official_min=18837,original_test_used=False,professor_test_used=False)
 m=joblib.load(root/'knn/model.joblib');x=m._fit_X;y=m.classes_[m._y];pc=PCA(n_components=512,svd_solver='covariance_eigh').fit(x);xt=np.ascontiguousarray(pc.transform(x)[:,:160]);del m,x
 off,_=f.read_training();assert not any('test' in k.lower() for k in off);oy=off['y_val'].astype(int);assert len(oy)==19200
 t=time.perf_counter();ot=np.concatenate([pc.transform(f.hybrid(off['X_val'][i:i+1024]))[:,:160] for i in range(0,len(oy),1024)]);ev('official_features','READY',elapsed_s=time.perf_counter()-t)
 mm=model(xt,y);t=time.perf_counter();d,i=mm.kneighbors(ot,n_neighbors=7);labels=y[i];s3=scores(d,labels,3);p3=s3.argmax(1);assert (p3==oy).sum()==18864,(p3==oy).sum();conf=s3.max(1)/np.maximum(s3.sum(1),1e-12);ev('PCA160','OFFICIAL_REPRODUCED',correct=18864,elapsed_s=time.perf_counter()-t)
 for file,z in candidates:
  name=z['condition'];ev(name,'OFFICIAL_START');t=time.perf_counter();par=z['params']
  try:
   if 'alpha' in par:
    w=np.maximum(pc.explained_variance_[:160],1e-10)**(-par['alpha']/2);m2=model(xt*w,y);pred=m2.predict(np.ascontiguousarray(ot*w));del m2
   else:
    q=scores(d,labels,par['k']).argmax(1);mask=(conf<par['threshold'])&(np.isin(p3,T)|np.isin(q,T));pred=p3.copy();pred[mask]=q[mask]
   o,cm,pcsv=met(oy,pred);o.update(n=19200,official_gate=o['correct']>=18837,method='sklearn exact neighbors; adaptive vote rule',elapsed_s=time.perf_counter()-t);(file.parent/'official_metrics.json').write_text(json.dumps(o,indent=2)+'\n');np.savetxt(file.parent/'official_confusion_matrix.csv',cm,fmt='%d',delimiter=',',header=','.join(L),comments='')
   with (file.parent/'official_per_class.csv').open('w') as fp:w=csv.writer(fp);w.writerow(['class','precision','recall','f1','support']);w.writerows([[c,*r] for c,r in zip(L,pcsv)])
   z.update(official_status='complete',official_correct=o['correct'],official_gate=o['official_gate'],accuracy_guardrails_pass=bool(o['official_gate']));file.write_text(json.dumps(z,indent=2)+'\n');ev(name,'OFFICIAL_COMPLETE',metrics=o)
  except Exception as e:ev(name,'ERROR',error=repr(e),traceback=traceback.format_exc())
 ev('protocol','COMPLETE')
if __name__=='__main__':
 with threadpool_limits(2):run()
