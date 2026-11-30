#!/usr/bin/env python3
"""Continuation of approved 2nd fine tuning; actual full fits and official validation.
Uses previous full feature matrix (verified reconstruction) and previous pilot split.
Native development predictions. Official vectorized libsvm OVO, crosschecked against
native full development predictions and a stratified official 640-image subset.
Only development/validation data; no independent Test. Never changes selection.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='2'
import sys,argparse,time,json,csv,hashlib,traceback,gc
from pathlib import Path
import numpy as np,joblib
from sklearn.svm import SVC
from sklearn.decomposition import PCA
from sklearn.metrics import confusion_matrix,precision_recall_fscore_support
from scipy.ndimage import affine_transform,label,distance_transform_edt
from threadpoolctl import threadpool_limits
p=argparse.ArgumentParser();p.add_argument('--private',required=True,type=Path);p.add_argument('--out',required=True,type=Path);p.add_argument('--cases',nargs='+',required=True);a=p.parse_args();root=a.private.resolve();out=a.out.resolve()
sys.path.insert(0,str(root/'kit'));import final_benchmark as f
L='0123456789ABCDEF';vy=np.load(root/'kit/handmade_validation_1280.npz')['y'].astype(int);base=np.load(root/'SVC_STEP00_C2_G2_pred.npy');assert len(vy)==1280 and (base==vy).sum()==1209
x=np.load(root/'svc_X.npy',mmap_mode='r');y=np.load(root/'svc_y.npy');v=np.load(root/'svc_dev_X.npy');assert x.shape==(82080,1108);off,wr=f.read_training();assert not any('test' in k.lower() for k in off);oy=off['y_val'].astype(int);assert len(oy)==19200
log=out/'logs'/('SVC_full_remaining_'+a.cases[0]+'.jsonl');rawv=np.load(root/'kit/handmade_validation_1280.npz')['X'];official_features=None

def event(step,name,status,**kw):
 r={'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'family':'SVC','step':step,'condition':name,'status':status,'seed':42,'threads':2,**kw};print(json.dumps(r,default=str),flush=True)
 with log.open('a') as q:q.write(json.dumps(r,default=str)+'\n')

def metrics(truth,pred):
 pp,rr,ff,s=precision_recall_fscore_support(truth,pred,labels=np.arange(16),zero_division=0);cm=confusion_matrix(truth,pred,labels=np.arange(16));return dict(correct=int((truth==pred).sum()),accuracy=float(np.mean(truth==pred)),macro_precision=float(pp.mean()),macro_recall=float(rr.mean()),macro_f1=float(ff.mean()),class_correct=dict(zip(L,np.diag(cm).astype(int).tolist())),target_correct=int(np.diag(cm)[[11,12,13]].sum())),cm,np.column_stack((pp,rr,ff,s))

def save_metrics(d,truth,pred,stem=''):
 m,cm,pc=metrics(truth,pred);np.savetxt(d/(stem+'confusion_matrix.csv'),cm,fmt='%d',delimiter=',',header=','.join(L),comments='')
 with (d/(stem+'per_class.csv')).open('w') as q:
  w=csv.writer(q);w.writerow(['class','precision','recall','f1','support']);w.writerows([[c,*r] for c,r in zip(L,pc)])
 return m

def get_official():
 global official_features
 if official_features is None:official_features=np.concatenate([f.hybrid(off['X_val'][i:i+1024]) for i in range(0,len(oy),1024)])
 return official_features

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

def official(m,vv,oo,pv,d,step,name):
 event(step,name,'OFFICIAL_START',method='vectorized RBF OVO; native full-dev and 640 official subset cross-check')
 t=time.perf_counter();dv,_=vector_predict(m,vv);assert np.array_equal(dv,pv),'native/vectorized dev mismatch'
 ri=np.random.default_rng(42);ii=np.sort(np.concatenate([ri.choice(np.flatnonzero(oy==c),40,False) for c in range(16)]));npred=m.predict(oo[ii]);pred,margin=vector_predict(m,oo);assert np.array_equal(pred[ii],npred),'native/vectorized official subset mismatch'
 om=save_metrics(d,oy,pred,'official_');om.update(n=19200,official_gate=om['correct']>=18984,native_dev_match=1280,native_official_subset_match=640,official_native_full=False,official_method='vectorized RBF OVO + native subset exact crosscheck',min_abs_pairwise_margin=margin,elapsed_s=time.perf_counter()-t)
 (d/'official_metrics.json').write_text(json.dumps(om,indent=2)+'\n');event(step,name,'OFFICIAL_COMPLETE',**om);return om

def augment(typ):
 # Same deterministic original pilot selection and transforms as Step04;
 # source rows also belong to the full training set. No validation transforms.
 ri=np.random.default_rng(42);xt=off['X_train'];yt=off['y_train'];ii=np.sort(np.concatenate([ri.choice(np.flatnonzero(yt==c),480,False) for c in range(16)]));hr=np.concatenate([wr[w]['X'] for w in f.W]);hy=np.concatenate([wr[w]['y'] for w in f.W]);hh=np.sort(np.concatenate([ri.choice(np.flatnonzero(hy==c),53,False) for c in range(16)]));pr=np.concatenate([xt[ii],hr[hh]]).reshape(-1,784);yy=np.r_[yt[ii],hy[hh]].astype(int);ri=np.random.default_rng(42);idx=np.sort(np.concatenate([ri.choice(np.flatnonzero(yy==c),100,False) for c in [11,12,13]]));added=[]
 for j,im in enumerate(pr[idx].reshape(-1,28,28)):
  mat=np.diag([1.,.86 if j%2 else 1.14]) if typ=='aspect' else np.array([[1.,0],[.12 if j%2 else -.12,1.]])
  added.append(affine_transform(im,mat,offset=np.array([13.5,13.5])-mat@np.array([13.5,13.5]),order=1,mode='constant',cval=0,prefilter=False))
 return f.hybrid(np.asarray(added)),yy[idx]

def geometry_raw(raw):
 c,_=f.deskew(f.BatchedCoM().transform(np.asarray(raw,dtype=np.float32).reshape(-1,784)))
 z=[]
 for im in c.reshape(-1,28,28):
  b=im>=64; yy,xx=np.where(b); h=yy.max()-yy.min()+1 if len(yy) else 1; w=xx.max()-xx.min()+1 if len(xx) else 1
  bg,n=label(~b);border=np.unique(np.r_[bg[0],bg[-1],bg[:,0],bg[:,-1]]);holes=len(set(np.arange(1,n+1))-set(border))
  z.append([w/h,holes,b.mean()*4,np.mean(distance_transform_edt(b)[b]) if b.any() else 0,np.mean(np.abs(np.diff(b.astype(float),axis=0))),np.mean(np.abs(np.diff(b.astype(float),axis=1)))])
 z=np.asarray(z,np.float32);return z/np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-6)
def geometry_train():
 # Reconstruct exactly the four groups of the approved SVC fit.
 raw=np.concatenate([wr[w]['X'] for w in f.W]);ry=np.concatenate([wr[w]['y'] for w in f.W]);wid=np.repeat(np.asarray(f.W),640);ix=f.balanced_nested_indices(wid,ry,seed=f.HAND_SEED+f.FULL_WRITER_OFFSET)[100]
 rng=np.random.default_rng(f.TARGET_SEED+f.FULL_WRITER_OFFSET);tg=np.sort(np.concatenate([rng.permutation(np.flatnonzero((wid==w)&(ry==c)))[:20] for w in f.W for c in f.TARGET_CLASSES]))
 def raw_aug(i,seed):
  r,_=f.size_jitter(raw,i,seed=seed);z,_=f.knn_stroke(r,strength=f.AUG_STRENGTH);return z
 groups=[off['X_train'],raw,raw_aug(ix,f.HAND_SEED+f.FULL_WRITER_OFFSET+100),raw_aug(tg,f.TARGET_SEED+f.FULL_WRITER_OFFSET+1000)]
 assert np.array_equal(y,np.r_[off['y_train'],ry,ry[ix],ry[tg]])
 # Check every group against the previous hybrid feature matrix. Feature verification uses chunks.
 result=[];k=0;max_diff=0.
 for group in groups:
  for i in range(0,len(group),1024):
   q=group[i:i+1024];h=f.hybrid(q);max_diff=max(max_diff,float(np.abs(h-x[k:k+len(q)]).max()));result.append(geometry_raw(q));k+=len(q)
 assert k==len(y) and max_diff<2e-6,(k,max_diff)
 event('STEP06','geometry_full_reconstruction','COMPLETE',n=k,hybrid_max_abs_diff=max_diff)
 return np.concatenate(result)
def geometry_aug(typ):
 # Return both hybrid and six shape features of the very same added images.
 ri=np.random.default_rng(42);xt=off['X_train'];yt=off['y_train'];ii=np.sort(np.concatenate([ri.choice(np.flatnonzero(yt==c),480,False) for c in range(16)]));hr=np.concatenate([wr[w]['X'] for w in f.W]);hy=np.concatenate([wr[w]['y'] for w in f.W]);hh=np.sort(np.concatenate([ri.choice(np.flatnonzero(hy==c),53,False) for c in range(16)]));pr=np.concatenate([xt[ii],hr[hh]]).reshape(-1,784);yy=np.r_[yt[ii],hy[hh]].astype(int);ri=np.random.default_rng(42);idx=np.sort(np.concatenate([ri.choice(np.flatnonzero(yy==c),100,False) for c in [11,12,13]]));added=[]
 for j,im in enumerate(pr[idx].reshape(-1,28,28)):
  mat=np.diag([1.,.86 if j%2 else 1.14]) if typ=='aspect' else np.array([[1.,0],[.12 if j%2 else -.12,1.]])
  added.append(affine_transform(im,mat,offset=np.array([13.5,13.5])-mat@np.array([13.5,13.5]),order=1,mode='constant',cval=0,prefilter=False))
 rr=np.asarray(added);return f.hybrid(rr),geometry_raw(rr),yy[idx]

def fit_case(name):
 # Explicit override: three previously rejected Pilot combinations are executed
 # in full because the team leader approved these specific follow-up experiments.
 cfg={'C2G2_TW2':(1.,2.),'C2G2_SW1.5':(1.5,1.),'C2G2_SW1.5_TW2':(1.5,2.)}
 step='STEP09' if name in cfg else 'STEP00' if name=='baseline_official' else 'STEP04' if name.startswith('targeted_') else 'STEP07' if name.startswith('PCA') else 'STEP06' if name.startswith('geometry_') else 'STEP10'
 d=out/'results'/'SVC'/step/name;d.mkdir(parents=True,exist_ok=True);event(step,name,'START',affinity=sorted(os.sched_getaffinity(0)))
 if name=='baseline_official':
  m=joblib.load(root/'svc_C2_G2_retrained.joblib');om=official(m,v,get_official(),base,d,step,name);event(step,name,'COMPLETE',official_correct=om['correct'],historical_official_correct=19003,official_match=om['correct']==19003);return
 xx=x;yy=y;vv=v;hw,tw=cfg.get(name,(1.,1.));transform=None;prep_start=time.perf_counter();params={'C':2,'gamma_multiplier':2,'handmade_weight':hw,'target_weight':tw,'historical_pilot_promotion_override':name in cfg}
 if name.startswith('targeted_'):
  typ=name.split('_')[1];zz,zy=augment(typ);xx=np.concatenate([x,zz]);yy=np.r_[y,zy];params.update(targeted_augmentation=typ,additional_rows=len(zy),augmentation_source='same training-only original rows as Step04 Pilot')
 if name.startswith('geometry_'):
  weight=float(name.split('weight')[1]);gp=root/'svc_geom_train.npy';gd=root/'svc_geom_dev.npy'
  if not gp.exists():np.save(gp,geometry_train())
  if not gd.exists():np.save(gd,geometry_raw(rawv))
  gt=np.load(gp);gv=np.load(gd);assert gt.shape==(len(y),6) and gv.shape==(len(vy),6)
  def mix(h,g):return np.c_[np.sqrt(1-weight)*h,np.sqrt(weight)*g]
  # Match pilot dtype and avoid allocating a full in-memory duplicate.
  probe=mix(x[:1],gt[:1]);xx=np.lib.format.open_memmap(root/f'svc_{name}_X.npy',mode='w+',dtype=probe.dtype,shape=(len(y),1114))
  for i in range(0,len(y),1024):xx[i:i+1024]=mix(x[i:i+1024],gt[i:i+1024])
  xx.flush();vv=mix(v,gv);params.update(geometry_weight=weight,geometry_features=6,feature_dtype=str(xx.dtype))
  def transform(h):return mix(h,geometry_raw(off['X_val']))
 if name.startswith('PCA'):
  dim=int(name[3:]);pc=PCA(n_components=dim,svd_solver='covariance_eigh').fit(x);xx=pc.transform(x);vv=pc.transform(v);transform=pc.transform;params.update(pca_dims=dim,explained_variance=float(pc.explained_variance_ratio_.sum()))
 weights=np.ones(len(yy));weights[76800:82080]=hw;weights[76800:82080][np.isin(yy[76800:82080],[11,12,13])]*=tw
 if name.startswith('geometry_'):
  sums=ss=0.;n=0
  for i in range(0,len(xx),1024):
   z=xx[i:i+1024];sums+=float(z.sum(dtype=np.float64));ss+=float(np.square(z,dtype=np.float64).sum());n+=z.size
  variance=ss/n-(sums/n)**2
 else:variance=xx.var()
 gamma=float(2/(xx.shape[1]*variance));prep_s=time.perf_counter()-prep_start;params.update(gamma=gamma,training_rows=len(yy),dims=xx.shape[1]);(d/'config.json').write_text(json.dumps(params,indent=2)+'\n')
 m=SVC(C=2,gamma=gamma,cache_size=200);t=time.perf_counter();m.fit(xx,yy,sample_weight=weights);fit=time.perf_counter()-t;event(step,name,'FIT_COMPLETE',fit_s=fit,**params);t=time.perf_counter();pv=m.predict(vv);dt=time.perf_counter()-t
 met=save_metrics(d,vy,pv);bm,_,_=metrics(vy,base);met.update(family='SVC',step=step,condition=name,scope='FULL_DEV',seed=42,threads=2,dev_n=1280,corrected=int(((base!=vy)&(pv==vy)).sum()),regressed=int(((base==vy)&(pv!=vy)).sum()),protected_pass=all(met['class_correct'][c]>=bm['class_correct'][c]-2 for c in '086'),target_pass=met['target_correct']>bm['target_correct'],prep_s=prep_s,fit_s=fit,batched_predict_s=dt,params=params,original_test_used=False,professor_test_used=False,automatic_adoption=False,**{k:params[k] for k in ['training_rows','dims']})
 met['development_gate']=met['correct']>bm['correct'] and met['macro_precision']>=bm['macro_precision'] and met['macro_f1']>bm['macro_f1'] and met['protected_pass'] and met['target_pass'];met['official_status']='not run: development gate failed' if not met['development_gate'] else 'pending';(d/'metrics.json').write_text(json.dumps(met,indent=2)+'\n');np.save(root/f'SVC_{step}_{name}_pred.npy',pv);event(step,name,'DEV_COMPLETE',**{k:v for k,v in met.items() if k not in ('step','condition','family','status')})
 if met['development_gate']:
  path=root/f'SVC_{step}_{name}.joblib';joblib.dump({'model':m,'pca':pc if name.startswith('PCA') else None,'params':params},path,compress=3);met['checkpoint_sha256']=hashlib.file_digest(open(path,'rb'),'sha256').hexdigest()
  oo=get_official();oo=transform(oo) if transform else oo;om=official(m,vv,oo,pv,d,step,name);met.update(official_correct=om['correct'],official_gate=om['official_gate'],official_status='complete vectorized/native cross-check')
 met['accuracy_guardrails_pass']=bool(met['development_gate'] and met.get('official_gate',False));(d/'metrics.json').write_text(json.dumps(met,indent=2)+'\n');event(step,name,'COMPLETE',**{k:v for k,v in met.items() if k not in ('step','condition','family','status')});del m,xx,yy,weights;gc.collect()
if __name__=='__main__':
 with threadpool_limits(2):
  for name in a.cases:
   try:fit_case(name)
   except Exception as e:event('RUN',name,'ERROR',error=repr(e),traceback=traceback.format_exc())
  event('RUN','remaining_full','COMPLETE')
