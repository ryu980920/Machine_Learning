#!/usr/bin/env python3
"""FT3: predeclared additional failure remedies. Same 8528 train-only pilot as Round2.
Pilot gate is not full-model approval. Independent tests excluded.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='2'
import argparse,sys,time,json,csv,traceback
from pathlib import Path
import numpy as np
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import confusion_matrix,precision_recall_fscore_support
from scipy.ndimage import affine_transform,grey_erosion,grey_dilation,label,distance_transform_edt
from threadpoolctl import threadpool_limits
p=argparse.ArgumentParser();p.add_argument('--private',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();root=a.private;out=a.out
sys.path.insert(0,str(root/'kit'));import final_benchmark as f
L='0123456789ABCDEF'
def hog_custom(raw,cell=7,block=2,bins=9):
    cells=28//cell;assert 28%cell==0 and 1<=block<=cells
    out=[];iy,ix=np.indices((28,28));ci=((iy//cell)*cells+ix//cell).reshape(1,784);nb=(cells-block+1)**2
    for start in range(0,len(raw),256):
      a=np.asarray(raw[start:start+256],dtype=np.float32).reshape(-1,28,28)/255.;n=len(a);gy,gx=np.gradient(a,axis=(1,2));mag=np.hypot(gx,gy).reshape(-1,784);ori=(np.arctan2(gy,gx)%np.pi).reshape(-1,784)*(bins/np.pi);fl=np.floor(ori);lo=fl.astype(np.int32)%bins;hi=(lo+1)%bins;hw=ori-fl;hist=np.zeros((n,cells*cells*bins),np.float32);bi=np.arange(n,dtype=np.int32)[:,None];np.add.at(hist,(bi,ci*bins+lo),mag*(1-hw));np.add.at(hist,(bi,ci*bins+hi),mag*hw);h=hist.reshape(n,cells,cells,bins);z=np.concatenate([h[:,i:i+block,j:j+block,:].reshape(n,-1) for i in range(cells-block+1) for j in range(cells-block+1)],1).reshape(n,nb,-1);z=z/np.maximum(np.linalg.norm(z,axis=2,keepdims=True),1e-6);z=np.minimum(z,.2);z=z/np.maximum(np.linalg.norm(z,axis=2,keepdims=True),1e-6);out.append(z.reshape(n,-1))
    return np.concatenate(out)
def center(raw):return f.deskew(f.BatchedCoM().transform(np.asarray(raw,dtype=np.float32).reshape(-1,784)))[0]
def feat(c,cell=7,block=2,bins=9):return f.hybrid_features(c,hog_custom(c,cell,block,bins),pixel_weight=.2)
def unit(x):return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-6)
def shape_features(c):
    out=[]
    for im in c.reshape(-1,28,28):
      b=im>=64;yy,xx=np.where(b);h=(yy.max()-yy.min()+1) if len(yy) else 1;w=(xx.max()-xx.min()+1) if len(xx) else 1;bg,n=label(~b);border=np.unique(np.r_[bg[0],bg[-1],bg[:,0],bg[:,-1]]);holes=len(set(np.arange(1,n+1))-set(border));out.append([w/h,holes,b.mean()*4,np.mean(distance_transform_edt(b)[b]) if b.any() else 0, np.mean(np.abs(np.diff(b.astype(float),axis=0))),np.mean(np.abs(np.diff(b.astype(float),axis=1)))])
    return unit(np.asarray(out,np.float32))
def normstroke(c):
    out=[]
    for im in c.reshape(-1,28,28):
      b=im>=64;dist=distance_transform_edt(b);th=dist[b].mean() if b.any() else 0;target=grey_erosion(im,size=(3,3)) if th>1.6 else grey_dilation(im,size=(3,3)) if th<1.2 else im;out.append(.8*im+.2*target)
    return np.asarray(out,np.float32).reshape(-1,784)


def ev(family,name,status,**kw):
 j={'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'family':family,'stage':'FT3_PILOT','condition':name,'status':status,**kw};print(json.dumps(j,default=str),flush=True)
 with (out/'logs'/'pilot_remedies.jsonl').open('a') as fp:fp.write(json.dumps(j,default=str)+'\n');fp.flush();os.fsync(fp.fileno())
def met(y,p):
 pp,rr,ff,s=precision_recall_fscore_support(y,p,labels=np.arange(16),zero_division=0);cm=confusion_matrix(y,p,labels=np.arange(16));return {'correct':int(np.trace(cm)),'accuracy':float(np.mean(y==p)),'macro_precision':float(pp.mean()),'macro_recall':float(rr.mean()),'macro_f1':float(ff.mean()),'class_correct':dict(zip(L,np.diag(cm).tolist())),'target_correct':int(np.diag(cm)[[11,12,13]].sum())},cm,np.c_[pp,rr,ff,s]
def run():
 off,wr=f.read_training();assert not any('test' in k.lower() for k in off)
 vv=np.load(root/'kit/handmade_validation_1280.npz');rawv=vv['X'];vy=vv['y'].astype(int);assert len(vy)==1280
 ri=np.random.default_rng(42);xt=off['X_train'];yt=off['y_train'];inds=np.sort(np.concatenate([ri.choice(np.flatnonzero(yt==c),480,False) for c in range(16)]));raw=np.concatenate([wr[w]['X'] for w in f.W]);yl=np.concatenate([wr[w]['y'] for w in f.W]);hh=np.sort(np.concatenate([ri.choice(np.flatnonzero(yl==c),53,False) for c in range(16)]));praw=np.concatenate([xt[inds],raw[hh]]).reshape(-1,784);y=np.r_[yt[inds],yl[hh]].astype(int);assert len(y)==8528
 ct=center(praw);cv=center(rawv);x=feat(ct);v=feat(cv);assert np.allclose(v,f.hybrid(rawv),atol=2e-6)
 base={family:np.load(root/f'{family}_STEP00_pilot_control_pred.npy') for family in ('KNN','SVC')};assert (base['KNN']==vy).sum()==1139 and (base['SVC']==vy).sum()==1184
 bm={family:met(vy,p)[0] for family,p in base.items()}
 ev('BOTH','protocol','START',seed=42,base=bm,conditions={'KNN':['HOG supplementary .05/.10','class-specific augmentation'], 'SVC':['geometry .025/.075','shape feature subsets at .05','PCA160','diverse sample retention .5/.75']},training_rows=8528,concurrent_local_eval_possible=True)
 def eval(family,name,xx,vv,yy,params):
  ev(family,name,'START',params=params);t=time.perf_counter()
  try:
   m=KNeighborsClassifier(n_neighbors=3,weights='distance',metric='euclidean',algorithm='brute',n_jobs=2) if family=='KNN' else SVC(C=2,gamma=float(2/(xx.shape[1]*xx.var())),cache_size=200)
   m.fit(xx,yy);fit=time.perf_counter()-t;t=time.perf_counter();p=m.predict(vv);pred_s=time.perf_counter()-t
   z,cm,pcsv=met(vy,p);b=bm[family];gate=z['correct']>b['correct'] and z['macro_precision']>=b['macro_precision'] and z['macro_f1']>b['macro_f1'] and z['target_correct']>b['target_correct'] and all(z['class_correct'][c]>=b['class_correct'][c]-2 for c in '086')
   z.update(family=family,condition=name,scope='NEW_STRATIFIED_PILOT_8528_BASE',pilot_gate=gate,training_rows=len(yy),dims=xx.shape[1],params=params,fit_s=fit,batched_predict_s=pred_s,baseline_correct=b['correct'],corrected=int(((base[family]!=vy)&(p==vy)).sum()),regressed=int(((base[family]==vy)&(p!=vy)).sum()),official_status='not run: pilot only',seed=42,threads=2,original_test_used=False,professor_test_used=False,automatic_adoption=False,concurrent_local_eval_possible=True)
   d=out/'results'/name;d.mkdir(exist_ok=True);(d/'metrics.json').write_text(json.dumps(z,indent=2)+'\n');np.savetxt(d/'confusion_matrix.csv',cm,fmt='%d',delimiter=',',header=','.join(L),comments='')
   with (d/'per_class.csv').open('w') as fp:w=csv.writer(fp);w.writerow(['class','precision','recall','f1','support']);w.writerows([[c,*r] for c,r in zip(L,pcsv)])
   ev(family,name,'COMPLETE',metrics=z)
  except Exception as e:ev(family,name,'ERROR',error=repr(e),traceback=traceback.format_exc())
 # Retain original Pixel-HOG and append finer HOG as a low-weight supplement.
 h=unit(hog_custom(ct,4,2,9));hv=unit(hog_custom(cv,4,2,9))
 for w in [.05,.10]:eval('KNN',f'FT3-KNN-PILOT-HOG-SUPP-{w}',np.c_[np.sqrt(1-w)*x,np.sqrt(w)*h],np.c_[np.sqrt(1-w)*v,np.sqrt(w)*hv],y,{'local_hog_cell':4,'supplement_weight':w})
 # Train-only class-specific geometry. Fixed distinct deformation per class.
 ri=np.random.default_rng(42);extra=[];ey=[]
 for c,typ,amp in [(11,'shear',.10),(12,'aspect',.06),(13,'aspect',.10),(5,'shear',.06)]:
  ids=np.sort(ri.choice(np.flatnonzero(y==c),100,False))
  for j,i in enumerate(ids):
   delta=amp if j%2 else -amp;mat=np.diag([1.,1.+delta]) if typ=='aspect' else np.array([[1.,0],[delta,1.]])
   extra.append(affine_transform(praw[i].reshape(28,28),mat,offset=np.array([13.5,13.5])-mat@np.array([13.5,13.5]),order=1,mode='constant',cval=0,prefilter=False));ey.append(c)
 eval('KNN','FT3-KNN-PILOT-CLASS-AUG',np.r_[x,f.hybrid(np.asarray(extra))],v,np.r_[y,ey],{'rows_per_class':100,'B':'shear .10','C':'aspect .06','D':'aspect .10','5':'shear .06'})
 g=shape_features(ct);gv=shape_features(cv)
 for w in [.025,.075]:eval('SVC',f'FT3-SVC-PILOT-GEOM-{w}',np.c_[np.sqrt(1-w)*x,np.sqrt(w)*g],np.c_[np.sqrt(1-w)*v,np.sqrt(w)*gv],y,{'weight':w,'features':'all six'})
 for name,ids in [('shape',[0,1,2]),('stroke',[3,4,5])]:eval('SVC',f'FT3-SVC-PILOT-GEOM-{name}',np.c_[np.sqrt(.95)*x,np.sqrt(.05)*unit(g[:,ids])],np.c_[np.sqrt(.95)*v,np.sqrt(.05)*unit(gv[:,ids])],y,{'weight':.05,'feature_indices':ids})
 pc=PCA(n_components=160,svd_solver='covariance_eigh').fit(x);px=pc.transform(x);pv=pc.transform(v);eval('SVC','FT3-SVC-PILOT-PCA160',px,pv,y,{'dims':160,'explained_variance':float(pc.explained_variance_ratio_.sum())})
 # Farthest-first coverage per class, on training-only PCA32 coordinates. Nested subsets.
 order=[]
 for c in range(16):
  ids=np.flatnonzero(y==c);z=px[ids,:32];first=int(np.argmin(np.sum((z-z.mean(0))**2,axis=1)));chosen=[first];mind=np.sum((z-z[first])**2,axis=1);mind[first]=-1
  while len(chosen)<int(len(ids)*.75):
   ix=int(mind.argmax());chosen.append(ix);mind=np.minimum(mind,np.sum((z-z[ix])**2,axis=1));mind[np.asarray(chosen)]=-1
  order.append(ids[np.asarray(chosen)])
 for frac in [.5,.75]:
  ix=np.sort(np.concatenate([order[c][:int((y==c).sum()*frac)] for c in range(16)]));eval('SVC',f'FT3-SVC-PILOT-DIVERSE-{frac}',x[ix],v,y[ix],{'keep_fraction':frac,'method':'training-only PCA32 farthest-first per class'})
 ev('BOTH','protocol','COMPLETE')
if __name__=='__main__':
 with threadpool_limits(2):run()
