#!/usr/bin/env python3
"""Recovery of checkpoints lost by a logger error. Fit the same libsvm RBF
one-versus-one subproblems, reuse only pairs whose rows/weights/kernel are
identical, assemble a native sklearn SVC. Exact previous dev predictions must
match for recovered configurations; use official vector/native subset check.
The recovery is labeled separately from original native training time.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='1'
from concurrent.futures import ThreadPoolExecutor,as_completed
from itertools import combinations
import copy, json, time, hashlib, gc, traceback
import numpy as np,joblib
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits
import svc_full_remaining as s
s.log=s.out/'logs/SVC_pairwise_recovery.jsonl'
step='STEP09';pairs=list(combinations(range(16),2));gamma=2.5654337406158447
base_model=joblib.load(s.root/'svc_C2_G2_retrained.joblib');assert base_model._gamma==gamma
x=s.x;y=s.y;v=s.v;assert np.array_equal(base_model.predict(v[:16]),s.base[:16])

def extract(model):
 ends=np.r_[0,np.cumsum(model.n_support_)];out={}
 for k,(i,j) in enumerate(pairs):
  a=np.r_[np.arange(ends[i],ends[i+1]),np.arange(ends[j],ends[j+1])];coef=np.r_[model.dual_coef_[j-1,ends[i]:ends[i+1]],model.dual_coef_[i,ends[j]:ends[j+1]]];keep=coef!=0
  out[i,j]=(model.support_[a[keep]],coef[keep],float(model.intercept_[k]),int(model.n_iter_[k]))
 return out

def weights(hw,tw):
 w=np.ones(len(y));w[76800:]=hw;w[76800:][np.isin(y[76800:],[11,12,13])]*=tw;return w

def fit_pair(pair,w):
 i,j=pair;idx=np.flatnonzero((y==i)|(y==j));m=SVC(C=2,gamma=gamma,cache_size=200).fit(x[idx],y[idx],sample_weight=w[idx]);return idx[m.support_],m._dual_coef_[0].copy(),float(m._intercept_[0]),int(m.n_iter_[0])

def assemble(pmap):
 m=copy.copy(base_model);ids=np.unique(np.concatenate([z[0] for z in pmap.values()]));ids=np.concatenate([ids[y[ids]==c] for c in range(16)]);m.support_=ids.astype(np.int32);m.support_vectors_=np.ascontiguousarray(x[ids],dtype=np.float64);m._n_support=np.bincount(y[ids].astype(int),minlength=16).astype(np.int32)
 pos=np.full(len(y),-1,dtype=int);pos[ids]=np.arange(len(ids));coef=np.zeros((15,len(ids)),dtype=np.float64);inter=[];its=[]
 for i,j in pairs:
  ind,a,b,n=pmap[i,j];p=pos[ind];ii=y[ind]==i;coef[j-1,p[ii]]=a[ii];coef[i,p[~ii]]=a[~ii];inter.append(b);its.append(n)
 m.dual_coef_=coef;m._dual_coef_=coef;m.intercept_=np.asarray(inter);m._intercept_=m.intercept_;m._num_iter=np.asarray(its,np.int32);m.n_iter_=m._num_iter;return m

def recovery(name,hw,tw,source,source_weights,check_previous=True):
 w=weights(hw,tw);pmap=extract(source);need=[]
 for i,j in pairs:
  idx=(y==i)|(y==j)
  if not np.array_equal(w[idx],source_weights[idx]):need.append((i,j))
 t=time.perf_counter();s.event(step,name,'PAIRWISE_RECOVERY_START',reused_pairs=120-len(need),refit_pairs=len(need),workers=2,inner_threads=1,source_model='previous identical binary subproblem weights')
 with ThreadPoolExecutor(max_workers=2) as pool:
  fut={pool.submit(fit_pair,p,w):p for p in need}
  for n,q in enumerate(as_completed(fut),1):
   pmap[fut[q]]=q.result()
   if n%12==0 or n==len(need):s.event(step,name,'PAIRWISE_PROGRESS',done=n,total=len(need),elapsed_s=time.perf_counter()-t)
 m=assemble(pmap);fit=time.perf_counter()-t;pv=m.predict(v);d=s.out/'results'/'SVC'/step/name;d.mkdir(parents=True,exist_ok=True)
 if check_previous:
  previous=np.load(s.root/f'SVC_{step}_{name}_pred.npy');assert np.array_equal(pv,previous),f'recovery mismatch {int((pv!=previous).sum())}'
 met=s.save_metrics(d,s.vy,pv);bm,_,_=s.metrics(s.vy,s.base);met.update(family='SVC',step=step,condition=name,scope='FULL_DEV',seed=42,threads=2,dev_n=1280,corrected=int(((s.base!=s.vy)&(pv==s.vy)).sum()),regressed=int(((s.base==s.vy)&(pv!=s.vy)).sum()),protected_pass=all(met['class_correct'][c]>=bm['class_correct'][c]-2 for c in '086'),target_pass=met['target_correct']>bm['target_correct'],recovery_fit_s=fit,recovery_previous_dev_match=1280 if check_previous else None,training_rows=len(y),dims=x.shape[1],params={'C':2,'gamma_multiplier':2,'gamma':gamma,'handmade_weight':hw,'target_weight':tw,'reused_pairs':120-len(need),'refit_pairs':len(need),'method':'native binary libsvm fits; identical unchanged pairs reused; assembled multiclass native sklearn SVC'},original_test_used=False,professor_test_used=False,automatic_adoption=False)
 if (d/'metrics.json').exists():
  old=json.loads((d/'metrics.json').read_text());met['original_native_fit_s']=old.get('fit_s');met['original_native_batched_predict_s']=old.get('batched_predict_s')
 met['development_gate']=met['correct']>bm['correct'] and met['macro_precision']>=bm['macro_precision'] and met['macro_f1']>bm['macro_f1'] and met['protected_pass'] and met['target_pass'];met['official_status']='pending' if met['development_gate'] else 'not run: development gate failed'
 (d/'metrics.json').write_text(json.dumps(met,indent=2)+'\n');np.save(s.root/f'SVC_{step}_{name}_pred.npy',pv)
 s.event(step,name,'DEV_COMPLETE',**{k:v for k,v in met.items() if k not in ('step','condition','family','status')})
 path=s.root/f'SVC_{step}_{name}.joblib';joblib.dump({'model':m,'pca':None,'params':met['params']},path,compress=3);met['checkpoint_sha256']=hashlib.file_digest(open(path,'rb'),'sha256').hexdigest()
 if met['development_gate']:
  om=s.official(m,v,s.get_official(),pv,d,step,name);met.update(official_correct=om['correct'],official_gate=om['official_gate'],official_status='complete vectorized/native cross-check')
 met['accuracy_guardrails_pass']=bool(met['development_gate'] and met.get('official_gate',False));(d/'metrics.json').write_text(json.dumps(met,indent=2)+'\n');s.event(step,name,'COMPLETE',**{k:v for k,v in met.items() if k not in ('step','condition','family','status')});return m,w

with threadpool_limits(1):
 # Independent check of reconstruction and binary solver equality on one pair.
 original=extract(base_model);rebuild=assemble(original);assert np.array_equal(rebuild.predict(v),s.base);p=(0,1);q=fit_pair(p,np.ones(len(y)));a=original[p];assert np.array_equal(a[0],q[0]);assert np.allclose(a[1],q[1],rtol=0,atol=1e-10);assert abs(a[2]-q[2])<1e-10
 s.event(step,'pairwise_recovery_reference','COMPLETE',native_baseline_dev_match=1280,reference_pair_support_coef_intercept_match=True,workers=2,inner_threads=1)
 try:
  # TW2 only changes 42 pairs, then SW1.5 all pairs, then reuse SW1.5 for 3-way.
  for name in s.a.cases:
   if name=='C2G2_TW2':recovery(name,1.,2.,base_model,np.ones(len(y)));gc.collect()
   elif name=='C2G2_SW1.5':sw,sw_w=recovery(name,1.5,1.,base_model,np.ones(len(y)))
   elif name=='C2G2_SW1.5_TW2':
    if 'sw' not in locals():sw=joblib.load(s.root/'SVC_STEP09_C2G2_SW1.5.joblib')['model'];sw_w=weights(1.5,1.)
    recovery(name,1.5,2.,sw,sw_w,False);gc.collect()
 except Exception as e:s.event('RUN','pairwise_recovery','ERROR',error=repr(e),traceback=traceback.format_exc());raise
 s.event('RUN','pairwise_recovery','COMPLETE')
