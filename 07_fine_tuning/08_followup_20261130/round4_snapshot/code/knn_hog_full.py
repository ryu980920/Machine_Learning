#!/usr/bin/env python3
"""Round4 exact full promotion of two local HOG supplements. Training only.
Reconstruct approved 113920 rows; feature check vs frozen checkpoint; original guardrails.
Private raw/predictions/memmaps not exported. Save all measured aggregates and failures.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='2'
import sys, time, json, csv, hashlib, traceback, gc, argparse
from pathlib import Path
import numpy as np, joblib, sklearn
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix,precision_recall_fscore_support
from threadpoolctl import threadpool_limits
p=argparse.ArgumentParser();p.add_argument('--private',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();root=a.private;out=a.out
sys.path.insert(0,str(root/'kit'));import final_benchmark as f
from final_knn_normal import sample_balanced,select_extra,BASE_FRACTION,STROKE_STRENGTH,ADDITIONAL_COUNT,WEAK_LABELS,SEED
L='0123456789ABCDEF'; (out/'logs').mkdir(exist_ok=True);(out/'results').mkdir(exist_ok=True);cache=out/'private_artifacts'/'knn';cache.mkdir(parents=True,exist_ok=True)
def ev(name,status,**kw):
 j={'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'family':'KNN','step':'FT4-STEP12','condition':name,'status':status,'seed':42,'threads':2,**kw};print(json.dumps(j,default=str),flush=True)
 with (out/'logs'/'knn_hog_full.jsonl').open('a') as fp:fp.write(json.dumps(j,default=str)+'\n');fp.flush();os.fsync(fp.fileno())
def unit(x):return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-6)
def center(raw):return f.deskew(f.BatchedCoM().transform(np.asarray(raw,dtype=np.float32).reshape(-1,784)))[0]
def hog_custom(raw,cell=7,block=2,bins=9):
 cells=28//cell;assert 28%cell==0 and 1<=block<=cells
 out=[];iy,ix=np.indices((28,28));ci=((iy//cell)*cells+ix//cell).reshape(1,784);nb=(cells-block+1)**2
 for start in range(0,len(raw),256):
  a=np.asarray(raw[start:start+256],dtype=np.float32).reshape(-1,28,28)/255.;n=len(a);gy,gx=np.gradient(a,axis=(1,2));mag=np.hypot(gx,gy).reshape(-1,784);ori=(np.arctan2(gy,gx)%np.pi).reshape(-1,784)*(bins/np.pi);fl=np.floor(ori);lo=fl.astype(np.int32)%bins;hi=(lo+1)%bins;hw=ori-fl;hist=np.zeros((n,cells*cells*bins),np.float32);bi=np.arange(n,dtype=np.int32)[:,None];np.add.at(hist,(bi,ci*bins+lo),mag*(1-hw));np.add.at(hist,(bi,ci*bins+hi),mag*hw);h=hist.reshape(n,cells,cells,bins);z=np.concatenate([h[:,i:i+block,j:j+block,:].reshape(n,-1) for i in range(cells-block+1) for j in range(cells-block+1)],1).reshape(n,nb,-1);z=z/np.maximum(np.linalg.norm(z,axis=2,keepdims=True),1e-6);z=np.minimum(z,.2);z=z/np.maximum(np.linalg.norm(z,axis=2,keepdims=True),1e-6);out.append(z.reshape(n,-1))
 return np.concatenate(out)
def feat(c):return f.hybrid_features(c,hog_custom(c,7,2,9),pixel_weight=.2)
def atomic(path,data):
 tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(data,indent=2,default=str)+'\n');tmp.replace(path)
def met(y,p,d=None,stem=''):
 pp,rr,ff,s=precision_recall_fscore_support(y,p,labels=np.arange(16),zero_division=0);cm=confusion_matrix(y,p,labels=np.arange(16));z={'correct':int(np.trace(cm)),'accuracy':float(np.mean(y==p)),'macro_precision':float(pp.mean()),'macro_recall':float(rr.mean()),'macro_f1':float(ff.mean()),'class_correct':dict(zip(L,np.diag(cm).tolist())),'target_correct':int(np.diag(cm)[[11,12,13]].sum())}
 if d is not None:
  np.savetxt(d/(stem+'confusion_matrix.csv'),cm,fmt='%d',delimiter=',',header=','.join(L),comments='')
  with (d/(stem+'per_class.csv')).open('w') as fp:w=csv.writer(fp);w.writerow(['class','precision','recall','f1','support']);w.writerows([[c,*r] for c,r in zip(L,np.c_[pp,rr,ff,s])])
 return z
def main():
 off,wr=f.read_training();assert not any('test' in k.lower() for k in off)
 V=np.load(root/'kit/handmade_validation_1280.npz');rawv=V['X'];vy=V['y'].astype(int);oy=off['y_val'].astype(int);assert len(vy)==1280 and len(oy)==19200
 m=joblib.load(root/'knn/model.joblib');xx=m._fit_X;y=m.classes_[m._y];assert xx.shape==(113920,1108)
 base=np.load(root/'KNN_STEP00_frozen_checkpoint_pred.npy');bm=met(vy,base);assert bm['correct']==1182 and bm['target_correct']==203
 ev('raw_rebuild','START');t=time.perf_counter();raw=off['X_train'];yl=off['y_train'];sel=sample_balanced(yl,fraction=BASE_FRACTION,seed=SEED);sz,_=f.size_jitter(raw,sel,seed=SEED);aug,_=f.knn_stroke(sz,strength=STROKE_STRENGTH);del sz
 extra=select_extra(yl,sel,ADDITIONAL_COUNT,[L.index(c) for c in WEAK_LABELS],seed=SEED+142);sz,_=f.size_jitter(raw,extra,seed=SEED+140);ex,_=f.knn_stroke(sz,strength=STROKE_STRENGTH);del sz
 hraw=np.concatenate([wr[w]['X'] for w in f.W]);hy=np.concatenate([wr[w]['y'] for w in f.W]);wid=np.repeat(np.asarray(f.W),640);ix=f.balanced_nested_indices(wid,hy,seed=f.HAND_SEED+f.FULL_WRITER_OFFSET);allidx=ix[100];q=ix[25];r=np.setdiff1d(ix[50],q,assume_unique=True);sz,_=f.size_jitter(hraw,allidx,seed=f.HAND_SEED+f.FULL_WRITER_OFFSET+100);ha,_=f.knn_stroke(sz,strength=f.AUG_STRENGTH);del sz
 pieces=[raw,aug,ex,hraw,ha,hraw[q],ha[r]];yy=np.r_[yl,yl[sel],yl[extra],hy,hy[allidx],hy[q],hy[allidx][r]].astype(int);assert np.array_equal(y,yy)
 # Train-only new features, reused between weights. Compare original features row-by-row.
 hp=cache/'hog_supplement.npy';h=np.lib.format.open_memmap(hp,mode='w+',dtype=np.float32,shape=(len(y),1296));k=0;err=0.
 for part in pieces:
  for i in range(0,len(part),1024):
   c=center(part[i:i+1024]);z=feat(c);err=max(err,float(np.max(np.abs(z-xx[k:k+len(c)]))));h[k:k+len(c)]=unit(hog_custom(c,4,2,9));k+=len(c)
  ev('raw_rebuild','GROUP_COMPLETE',rows=k,max_abs_feature_difference=err)
 assert k==len(y) and err<2e-6;h.flush();shared=time.perf_counter()-t;ev('raw_rebuild','COMPLETE',rows=k,max_abs_feature_difference=err,shared_prep_s=shared)
 del pieces,aug,ex,ha,hraw;gc.collect();cv=center(rawv);v=feat(cv);hv=unit(hog_custom(cv,4,2,9));assert np.allclose(v,np.load(root/'dev_features.npy'),atol=2e-6)
 # Original full train shape/dtype; use disk-backed exact float64 feature weights as in pilot.
 for w in [.05,.1]:
  name=f'FT4-KNN-HOG-SUPP-{w}';d=out/'results'/name;d.mkdir(exist_ok=True);ev(name,'START',weight=w,training_rows=len(y),dims=2404)
  try:
   cfg={'condition':name,'supplement_weight':w,'local_hog_cell':4,'training_rows':len(y),'dims':2404,'seed':42,'threads':2,'original_test_used':False,'professor_test_used':False};atomic(d/'config.json',cfg)
   t=time.perf_counter();path=cache/'weighted.npy';X=np.lib.format.open_memmap(path,mode='w+',dtype=np.float64,shape=(len(y),2404))
   for i in range(0,len(y),1024):
    j=min(len(y),i+1024);X[i:j,:1108]=np.sqrt(1-w)*xx[i:j];X[i:j,1108:]=np.sqrt(w)*h[i:j]
   X.flush();vv=np.c_[np.sqrt(1-w)*v,np.sqrt(w)*hv];prep=time.perf_counter()-t
   t=time.perf_counter();kn=KNeighborsClassifier(n_neighbors=3,weights='distance',metric='euclidean',algorithm='brute',n_jobs=2).fit(X,y);fit=time.perf_counter()-t
   t=time.perf_counter();pred=kn.predict(vv);elapsed=time.perf_counter()-t;z=met(vy,pred,d);gate=z['correct']>bm['correct'] and z['macro_precision']>=bm['macro_precision'] and z['macro_f1']>bm['macro_f1'] and z['target_correct']>bm['target_correct'] and all(z['class_correct'][c]>=bm['class_correct'][c]-2 for c in '086')
   z.update(**cfg,family='KNN',scope='FULL_DEV',prep_s=prep,shared_reconstruction_s=shared,fit_s=fit,batched_predict_s=elapsed,development_gate=gate,corrected=int(((base!=vy)&(pred==vy)).sum()),regressed=int(((base==vy)&(pred!=vy)).sum()),official_status='pending' if gate else 'not run: development gate failed',automatic_adoption=False);atomic(d/'metrics.json',z);np.save(cache/(name+'_pred.npy'),pred);ev(name,'DEV_COMPLETE',metrics=z)
   if gate:
    t=time.perf_counter();op=[]
    for i in range(0,len(oy),256):
     co=center(off['X_val'][i:i+256]);ov=np.c_[np.sqrt(1-w)*feat(co),np.sqrt(w)*unit(hog_custom(co,4,2,9))];op.append(kn.predict(ov))
    op=np.concatenate(op);o=met(oy,op,d,'official_');o.update(n=19200,official_gate=o['correct']>=18837,method='native sklearn KNN exact batch',elapsed_s=time.perf_counter()-t);atomic(d/'official_metrics.json',o);z.update(official_status='complete',official_correct=o['correct'],accuracy_guardrails_pass=o['official_gate']);atomic(d/'metrics.json',z);ev(name,'OFFICIAL_COMPLETE',metrics=o)
   del kn,X;gc.collect();path.unlink(missing_ok=True);ev(name,'COMPLETE',gate=gate)
  except BaseException as e:ev(name,'ERROR',error=repr(e),traceback=traceback.format_exc());raise
if __name__=='__main__':
 with threadpool_limits(2),sklearn.config_context(working_memory=128):
  try:main()
  except BaseException as e:ev('run','ERROR',error=repr(e),traceback=traceback.format_exc());raise
