#!/usr/bin/env python3
"""Approved 2026-11-30 Combined model inference. Trusted SHA-pinned joblib only."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='2'
import argparse, csv, hashlib, json, sys, tempfile, zipfile
from pathlib import Path
import numpy as np, joblib
from scipy.ndimage import label,distance_transform_edt
from threadpoolctl import threadpool_limits
LABELS='0123456789ABCDEF'
SHA={'KNN_Combined':'bfedb56e194be82c89bf1e60bc19e77914f911724b9254897caa83624390c64f','SVC_Combined':'c0840adebd8a28c33b542f3f55f20619dbf62fbe29422f8d3e26107cc9e34727'}
def digest(p):
 with p.open('rb') as fp:return hashlib.file_digest(fp,'sha256').hexdigest()
def votes(d,labels,k):
 d=d[:k];w=np.divide(1,d,out=np.zeros_like(d),where=d!=0)
 if (d==0).any():w=(d==0).astype(float)
 return np.bincount(labels[:k],weights=w,minlength=16)
class Search:
 def __init__(self,m):
  self.m=m;self.x=np.ascontiguousarray(m._fit_X);self.y=m.classes_[m._y];self.norm=np.einsum('ij,ij->i',self.x,self.x,dtype=np.float64);self.maxnorm=float(self.norm.max());self.fallback=0
 def nearest(self,q,k):
  q=np.asarray(q,dtype=self.x.dtype).reshape(-1);qn=float(np.dot(q.astype(float),q.astype(float)));u=np.finfo(self.x.dtype).eps;bound=2*(len(q)+2)*u/(1-(len(q)+2)*u)*np.sqrt(self.maxnorm*qn)+1e-10
  approx=self.norm+qn-2*np.asarray(self.x@q,dtype=float);cut=float(np.partition(approx,k-1)[k-1]);idx=np.flatnonzero(approx<=cut+2*bound)
  dist=np.sum((self.x[idx].astype(float)-q.astype(float))**2,axis=1);order=np.argsort(dist,kind='stable');i=idx[order[:k]];d=dist[order[:k]]
  # Equal/near-equal boundary can change native tie ordering. Preserve native behavior.
  if len(order)>k and abs(dist[order[k]]-d[-1])<1e-10:
   self.fallback+=1;dd,ii=self.m.kneighbors(q.reshape(1,-1),n_neighbors=k);return dd[0],self.y[ii[0]]
  return np.sqrt(d),self.y[i]
def geometry_raw(raw,f):
 c,_=f.deskew(f.BatchedCoM().transform(np.asarray(raw,dtype=np.float32).reshape(-1,784)))
 z=[]
 for im in c.reshape(-1,28,28):
  b=im>=64;yy,xx=np.where(b);h=yy.max()-yy.min()+1 if len(yy) else 1;w=xx.max()-xx.min()+1 if len(xx) else 1
  bg,n=label(~b);border=np.unique(np.r_[bg[0],bg[-1],bg[:,0],bg[:,-1]]);holes=len(set(np.arange(1,n+1))-set(border));z.append([w/h,holes,b.mean()*4,np.mean(distance_transform_edt(b)[b]) if b.any() else 0,np.mean(np.abs(np.diff(b.astype(float),axis=0))),np.mean(np.abs(np.diff(b.astype(float),axis=1)))])
 z=np.asarray(z,np.float32);return z/np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-6)
class ApprovedPredictor:
 def __init__(self,family,path,feature_module):
  self.family=family;self.f=feature_module
  if digest(Path(path))!=SHA[family]:raise ValueError('Checkpoint SHA-256 mismatch')
  ck=joblib.load(path);self.model=ck['model'];self.pc=ck.get('pca');self.params=ck['params']
  assert np.array_equal(self.model.classes_,np.arange(16))
  if family=='KNN_Combined':
   assert self.model._fit_X.shape==(113920,160) and self.pc.n_components_==512
   self.search=Search(self.model)
  else:
   assert self.model.n_features_in_==1114 and self.params['geometry_weight']==.05 and self.params['handmade_weight']==1.5
 def predict_one(self,img):
  f=self.f;raw=np.asarray(img).reshape(1,784);h=f.hybrid(raw)
  if self.family=='SVC_Combined':
   g=.05;z=np.c_[np.sqrt(1-g)*h,np.sqrt(g)*self.geometry(raw)];return int(self.model.predict(z)[0])
  h=np.ascontiguousarray(self.pc.transform(h)[:,:160]);d,l=self.search.nearest(h,7);v=votes(d,l,3);p3=int(v.argmax());p7=int(votes(d,l,7).argmax());return p7 if v.max()/max(v.sum(),1e-12)<.65 and (p3 in {11,12,13} or p7 in {11,12,13}) else p3
 def geometry(self,raw):
  return geometry_raw(raw,self.f)
 def predict(self,x):
  with threadpool_limits(2):return np.asarray([self.predict_one(r) for r in x],dtype=int)
def main():
 p=argparse.ArgumentParser();p.add_argument('--family',choices=SHA,required=True);p.add_argument('--kit',type=Path,required=True,help='trusted original evaluation kit ZIP, or extracted directory with final_benchmark.py and sources');p.add_argument('--model',type=Path,required=True);p.add_argument('--input',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 if a.out.exists():raise FileExistsError(a.out)
 with tempfile.TemporaryDirectory() as td:
  root=a.kit
  if a.kit.is_file():
   root=Path(td)
   with zipfile.ZipFile(a.kit) as z:
    for n in z.namelist():
     if n=='final_benchmark.py' or n.startswith('sources/'):
      if not Path(n).is_absolute() and '..' not in Path(n).parts:z.extract(n,root)
  sys.path.insert(0,str(root));import final_benchmark as fb
  with np.load(a.input,allow_pickle=False) as z:
   x=z['X' if 'X' in z.files else 'img'];assert x.size%784==0 and np.isfinite(x).all() and x.min()>=0 and x.max()<=255;x=x.reshape(-1,784)
   ids=z['sample_index'] if 'sample_index' in z.files else np.arange(len(x));collectors=z['collector_id'] if 'collector_id' in z.files else np.full(len(x),-1)
  assert len(ids)==len(collectors)==len(x)
  with threadpool_limits(2):pred=ApprovedPredictor(a.family,a.model,fb).predict(x)
  a.out.parent.mkdir(parents=True,exist_ok=True)
  with a.out.open('x',newline='',encoding='utf-8') as fp:
   w=csv.writer(fp);w.writerow(['collector','index','prediction','label_id']);w.writerows((int(c),int(i),LABELS[int(j)],int(j)) for c,i,j in zip(collectors,ids,pred))
  print('Predictions saved:',len(pred),a.out)
if __name__=='__main__':main()
