#!/usr/bin/env python3
"""Private evaluation of a verified GitHub fit artifact. No upload of private images or predictions."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='2'
import argparse,sys,time,json,csv,hashlib,traceback
from pathlib import Path
import numpy as np,joblib
from scipy.ndimage import label,distance_transform_edt
from sklearn.metrics import confusion_matrix,precision_recall_fscore_support
from threadpoolctl import threadpool_limits
p=argparse.ArgumentParser();p.add_argument('--private',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--fit',type=Path,required=True);p.add_argument('--artifact-id',required=True);a=p.parse_args();root=a.private;out=a.out;src=a.fit
sys.path.insert(0,str(root/'kit'));import final_benchmark as f
L='0123456789ABCDEF'
def geometry_raw(raw):
 c,_=f.deskew(f.BatchedCoM().transform(np.asarray(raw,dtype=np.float32).reshape(-1,784)))
 z=[]
 for im in c.reshape(-1,28,28):
  b=im>=64; yy,xx=np.where(b); h=yy.max()-yy.min()+1 if len(yy) else 1; w=xx.max()-xx.min()+1 if len(xx) else 1
  bg,n=label(~b);border=np.unique(np.r_[bg[0],bg[-1],bg[:,0],bg[:,-1]]);holes=len(set(np.arange(1,n+1))-set(border))
  z.append([w/h,holes,b.mean()*4,np.mean(distance_transform_edt(b)[b]) if b.any() else 0,np.mean(np.abs(np.diff(b.astype(float),axis=0))),np.mean(np.abs(np.diff(b.astype(float),axis=1)))])
 z=np.asarray(z,np.float32);return z/np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-6)

def vector_predict(m,z):
 # Pairwise decision sign and vote matches libsvm's OVO for multiclass SVC.
 sv=m.support_vectors_;ends=np.r_[0,np.cumsum(m.n_support_)];nclass=len(m.classes_);pairs=[(i,j) for i in range(nclass) for j in range(i+1,nclass)];coef=np.zeros((len(sv),len(pairs)),dtype=np.float64)
 for k,(i,j) in enumerate(pairs):
  coef[ends[i]:ends[i+1],k]=m.dual_coef_[j-1,ends[i]:ends[i+1]]
  coef[ends[j]:ends[j+1],k]=m.dual_coef_[i,ends[j]:ends[j+1]]
 sn=np.einsum('ij,ij->i',sv,sv);pred=[];min_margin=float('inf')
 for start in range(0,len(z),128):
  zz=np.asarray(z[start:start+128],dtype=np.float64);k=zz@sv.T;k*=-2;k+=np.einsum('ij,ij->i',zz,zz)[:,None];k+=sn[None,:];np.maximum(k,0,out=k);k*=-m._gamma;np.exp(k,out=k);scores=k@coef+m.intercept_[None,:];min_margin=min(min_margin,float(np.min(np.abs(scores))));votes=np.zeros((len(zz),nclass),np.int16)
  for q,(i,j) in enumerate(pairs):
   positive=scores[:,q]>0;votes[:,i]+=positive;votes[:,j]+=~positive
  pred.append(m.classes_[votes.argmax(1)])
 return np.concatenate(pred),min_margin



def save(d,truth,pred,stem=''):
 pp,rr,ff,s=precision_recall_fscore_support(truth,pred,labels=np.arange(16),zero_division=0);cm=confusion_matrix(truth,pred,labels=np.arange(16));np.savetxt(d/(stem+'confusion_matrix.csv'),cm,fmt='%d',delimiter=',',header=','.join(L),comments='')
 with (d/(stem+'per_class.csv')).open('w') as q:
  w=csv.writer(q);w.writerow(['class','precision','recall','f1','support']);w.writerows([[c,*r] for c,r in zip(L,np.c_[pp,rr,ff,s])])
 return dict(correct=int(np.trace(cm)),accuracy=float(np.mean(truth==pred)),macro_precision=float(pp.mean()),macro_recall=float(rr.mean()),macro_f1=float(ff.mean()),class_correct=dict(zip(L,np.diag(cm).tolist())),target_correct=int(np.diag(cm)[[11,12,13]].sum()))
def main():
 man=json.loads((src/'fit_manifest.json').read_text());name=man['condition'];d=out/'results'/('SVC-'+name);d.mkdir(parents=True,exist_ok=True)
 def ev(status,**kw):
  r={'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'family':'SVC','condition':name,'status':status,'artifact_id':a.artifact_id,**kw};print(json.dumps(r,default=str),flush=True)
  with (out/'logs'/'svc_runner_eval.jsonl').open('a') as fp:fp.write(json.dumps(r,default=str)+'\n');fp.flush();os.fsync(fp.fileno())
 try:
  with (src/'model.joblib').open('rb') as fp:actual=hashlib.file_digest(fp,'sha256').hexdigest()
  assert actual==man['checkpoint_sha256'];assert not man['private_development_used'] and not man['original_test_used'] and not man['professor_test_used']
  (d/'fit_manifest.json').write_text(json.dumps(man,indent=2)+'\n');ev('CHECKPOINT_VERIFIED',sha256=actual,fit_s=man['fit_s'])
  ckpt=joblib.load(src/'model.joblib');m=ckpt['model'];pc=ckpt.get('pca');z=np.load(root/'kit/handmade_validation_1280.npz');raw=z['X'];vy=z['y'].astype(int);v=np.load(root/'svc_dev_X.npy');base=np.load(root/'SVC_STEP00_C2_G2_pred.npy');assert (base==vy).sum()==1209
  g=man['geometry_weight']
  def mix(h,raw):
   if pc is not None:return pc.transform(h)
   if g is None:return h
   gf=geometry_raw(raw);ids=man.get('geometry_feature_indices')
   if ids is not None:
    gf=gf[:,ids];gf=gf/np.maximum(np.linalg.norm(gf,axis=1,keepdims=True),1e-6)
   return np.c_[np.sqrt(1-g)*h,np.sqrt(g)*gf]
  vv=mix(v,raw);t=time.perf_counter();pv=m.predict(vv);dt=time.perf_counter()-t
  z=save(d,vy,pv);_,rr,_,_=precision_recall_fscore_support(vy,base,labels=np.arange(16),zero_division=0);bcorrect={c:int(round(rr[i]*80)) for i,c in enumerate(L)}
  z.update(family='SVC',condition=name,step=man['step'],artifact_id=a.artifact_id,scope='FULL_DEV',seed=42,threads=2,dev_n=1280,checkpoint_sha256=actual,fit_s=man['fit_s'],training_rows=man['training_rows'],batched_predict_s=dt,corrected=int(((base!=vy)&(pv==vy)).sum()),regressed=int(((base==vy)&(pv!=vy)).sum()),protected_pass=all(z['class_correct'][c]>=bcorrect[c]-2 for c in '086'),target_pass=z['target_correct']>sum(bcorrect[c] for c in 'BDC'),original_test_used=False,professor_test_used=False,automatic_adoption=False)
  z['development_gate']=z['correct']>1209 and z['macro_precision']>=.9460499800415427 and z['macro_f1']>.9441366722358595 and z['protected_pass'] and z['target_pass'];z['official_status']='pending' if z['development_gate'] else 'not run: development gate failed';(d/'metrics.json').write_text(json.dumps(z,indent=2)+'\n');ev('DEV_COMPLETE',metrics=z)
  if not z['development_gate']:return
  off,_=f.read_training();assert not any('test' in k.lower() for k in off);oy=off['y_val'].astype(int);assert len(oy)==19200
  oo=np.concatenate([mix(f.hybrid(off['X_val'][i:i+1024]),off['X_val'][i:i+1024]) for i in range(0,len(oy),1024)])
  ev('OFFICIAL_START');t=time.perf_counter();dv,_=vector_predict(m,vv);assert np.array_equal(dv,pv)
  ri=np.random.default_rng(42);ii=np.sort(np.concatenate([ri.choice(np.flatnonzero(oy==c),40,False) for c in range(16)]));native=m.predict(oo[ii]);pred,margin=vector_predict(m,oo);assert np.array_equal(pred[ii],native)
  om=save(d,oy,pred,'official_');om.update(n=19200,official_gate=om['correct']>=18984,method='vectorized RBF OVO, native full development and 640 official subset cross-check',native_dev_match=1280,native_official_subset_match=640,min_abs_pairwise_margin=margin,elapsed_s=time.perf_counter()-t);(d/'official_metrics.json').write_text(json.dumps(om,indent=2)+'\n');z.update(official_status='complete',official_correct=om['correct'],official_gate=om['official_gate'],accuracy_guardrails_pass=om['official_gate']);(d/'metrics.json').write_text(json.dumps(z,indent=2)+'\n');ev('OFFICIAL_COMPLETE',metrics=om)
 except BaseException as e:ev('ERROR',error=repr(e),traceback=traceback.format_exc());raise
if __name__=='__main__':
 with threadpool_limits(2):main()
