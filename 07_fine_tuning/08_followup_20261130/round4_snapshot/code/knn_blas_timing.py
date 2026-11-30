#!/usr/bin/env python3
"""Separate optimized Batch1 backend. Never mix timing with native sklearn protocol.
Training-only cached norms and BLAS screening; recompute close distances in float64.
Native fallback on near-ties at cutoff. All timed decisions audited vs native batch reference.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='2'
import argparse,sys,time,json,hashlib,uuid
from pathlib import Path
import numpy as np,joblib
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier
from threadpoolctl import threadpool_limits
p=argparse.ArgumentParser();p.add_argument('--private',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--max-blocks',type=int,default=200);a=p.parse_args();root=a.private;D=a.out/'results'/'KNN_blas_timing';D.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(root/'kit'));import final_benchmark as f
NAMES=['baseline','PCA128','PCA160','PCA160_adaptive_0.65_K7'];T={11,12,13};sid=uuid.uuid4().hex

def digest(p):
 with p.open('rb') as fp:return hashlib.file_digest(fp,'sha256').hexdigest()
def atomic(p,j):
 t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(j,indent=2,default=str)+'\n');t.replace(p)
def event(status,**kw):
 j={'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'family':'KNN','condition':'BLAS_screen_exact_refine_batch1','status':status,'session':sid,**kw};print(json.dumps(j,default=str),flush=True)
 with (a.out/'logs'/'knn_blas_timing.jsonl').open('a') as fp:fp.write(json.dumps(j,default=str)+'\n');fp.flush();os.fsync(fp.fileno())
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
def main():
 env=f.environment();contract={'dataset_sha256':digest(root/'kit/handmade_validation_1280.npz'),'checkpoint_sha256':digest(root/'knn/model.joblib'),'cpu':env['cpu'],'affinity':env['cpu_affinity'],'versions':env['versions'],'python':env['python'],'threads':2,'n':1280,'repeats':5,'block':32,'models':NAMES,'method':'BLAS squared-distance candidate screening, float64 exact refine, native cutoff-tie fallback; distinct from native timing','original_test_used':False,'professor_test_used':False}
 if (D/'protocol.json').exists():assert json.loads((D/'protocol.json').read_text())==contract
 else:atomic(D/'protocol.json',contract)
 m=joblib.load(root/'knn/model.joblib');x=m._fit_X;y=m.classes_[m._y];assert x.shape==(113920,1108)
 raw=np.load(root/'kit/handmade_validation_1280.npz')['X'].reshape(-1,784);vy=np.load(root/'kit/handmade_validation_1280.npz')['y'];pc=PCA(n_components=512,svd_solver='covariance_eigh').fit(x);xt=pc.transform(x);ms={dim:KNeighborsClassifier(n_neighbors=3,weights='distance',metric='euclidean',algorithm='brute',n_jobs=2).fit(np.ascontiguousarray(xt[:,:dim]),y) for dim in [128,160]};del xt
 search={'baseline':Search(m),'PCA128':Search(ms[128]),'PCA160':Search(ms[160])};expected={n:np.load(root/('KNN_STEP00_frozen_checkpoint_pred.npy' if n=='baseline' else 'KNN_STEP01_PCA128_pred.npy' if n=='PCA128' else 'KNN_STEP02_PCA160_pred.npy')) for n in NAMES[:3]}
 # Native adaptive reference (all 1280), outside timing.
 vv=np.ascontiguousarray(pc.transform(np.load(root/'dev_features.npy'))[:,:160]);ds,ix=ms[160].kneighbors(vv,n_neighbors=7);pred=[]
 for d,l in zip(ds,y[ix]):
  v=votes(d,l,3);p3=int(v.argmax());p7=int(votes(d,l,7).argmax());pred.append(p7 if v.max()/max(v.sum(),1e-12)<.65 and (p3 in T or p7 in T) else p3)
 expected[NAMES[-1]]=np.asarray(pred);assert (expected[NAMES[-1]]==vy).sum()==1185
 def infer(name,img):
  h=f.hybrid(img.reshape(1,-1));adapt='adaptive' in name;s=search['PCA160' if adapt else name]
  if name!='baseline':h=np.ascontiguousarray(pc.transform(h)[:,:128 if name=='PCA128' else 160])
  d,l=s.nearest(h,7 if adapt else 3);v=votes(d,l,3);p3=int(v.argmax())
  if adapt:
   p7=int(votes(d,l,7).argmax());return p7 if v.max()/max(v.sum(),1e-12)<.65 and (p3 in T or p7 in T) else p3
  return p3
 event('START',protocol=contract)
 for i in range(16):
  for name in NAMES:assert infer(name,raw[i])==expected[name][i],('warmup',name,i)
 count=0
 for rep in range(5):
  for start in range(0,1280,32):
   fp=D/f'pass{rep+1:02d}_block{start//32+1:02d}.json'
   if fp.exists():continue
   if count>=a.max_blocks:break
   durations={n:[] for n in NAMES};wrong={n:0 for n in NAMES}
   for i in range(start,start+32):
    order=NAMES[(i+rep)%4:]+NAMES[:(i+rep)%4]
    for name in order:
     t=time.perf_counter_ns();pred=infer(name,raw[i]);durations[name].append((time.perf_counter_ns()-t)/1e6);wrong[name]+=int(pred!=expected[name][i])
   row={'session':sid,'repeat':rep+1,'start':start,'n':32,'sum_ms':{n:float(sum(v)) for n,v in durations.items()},'mismatches':wrong,'end_to_end_batch1':True,'native_cutoff_tie_fallback_total':{n:s.fallback for n,s in search.items()}};atomic(fp,row);event('BLOCK_COMPLETE',**row)
   assert not any(wrong.values()),wrong
   count+=1
  if count>=a.max_blocks:break
 blocks=[json.loads(p.read_text()) for p in D.glob('pass*_block*.json')];n=sum(b['n'] for b in blocks);met={'n_measured_per_model':n,'required_per_model':6400,'completed_blocks':len(blocks),'mean_ms':{name:sum(b['sum_ms'][name] for b in blocks)/n for name in NAMES},'mismatches':{name:sum(b['mismatches'][name] for b in blocks) for name in NAMES},'formal_count_complete':n==6400,'native_timing':False,'independent_of_local_svc_workload':'operator must ensure','sessions':sorted(set(b['session'] for b in blocks))};atomic(D/'summary.json',met);event('COMPLETE' if n==6400 else 'PARTIAL',metrics=met)
if __name__=='__main__':
 with threadpool_limits(2):main()
