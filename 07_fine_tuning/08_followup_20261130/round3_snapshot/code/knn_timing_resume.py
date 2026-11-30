#!/usr/bin/env python3
"""Resume native, private, end-to-end Batch1 latency test at atomic 32-image blocks.
Do not run simultaneously with another local training/evaluation process.
Five passes over exactly 1280 images; rotates model order. Record session and CPU/software.
Blocks are reusable only with identical dataset, checkpoint, environment and model definitions.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='2'
import argparse,sys,time,json,hashlib,platform,uuid
from pathlib import Path
import numpy as np,joblib
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier
from threadpoolctl import threadpool_limits
p=argparse.ArgumentParser();p.add_argument('--private',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--max-blocks',type=int,default=200);a=p.parse_args();root=a.private;out=a.out
sys.path.insert(0,str(root/'kit'));import final_benchmark as f
N=1280;REPS=5;BLOCK=32;NAMES=['baseline','PCA128','PCA160','PCA160_adaptive_0.65_K7'];T=np.array([11,12,13]);D=out/'results'/'KNN_native_timing';D.mkdir(parents=True,exist_ok=True);(out/'logs').mkdir(exist_ok=True);sid=uuid.uuid4().hex

def digest(path):
 with path.open('rb') as fp:return hashlib.file_digest(fp,'sha256').hexdigest()
def atomic(path,data):
 tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(data,indent=2,default=str)+'\n');tmp.replace(path)
def ev(status,**kw):
 j={'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'family':'KNN','condition':'native_matched_batch1_resume','status':status,'session':sid,**kw};print(json.dumps(j,default=str),flush=True)
 with (out/'logs'/'knn_native_timing.jsonl').open('a') as fp:fp.write(json.dumps(j,default=str)+'\n');fp.flush();os.fsync(fp.fileno())
def votes(d,labels,k):
 d=d[:k];w=np.divide(1,d,out=np.zeros_like(d),where=d!=0)
 if (d==0).any():w=(d==0).astype(float)
 return np.bincount(labels[:k],weights=w,minlength=16)
def adaptive(mm,q):
 d,i=mm.kneighbors(q,n_neighbors=7);labels=mm.classes_[mm._y[i[0]]];s=votes(d[0],labels,3);p3=int(s.argmax());q7=int(votes(d[0],labels,7).argmax());return q7 if s.max()/max(s.sum(),1e-12)<.65 and (p3 in T or q7 in T) else p3
def run():
 env=f.environment();contract={'dataset_sha256':digest(root/'kit/handmade_validation_1280.npz'),'checkpoint_sha256':digest(root/'knn/model.joblib'),'versions':env['versions'],'cpu':env['cpu'],'affinity':env['cpu_affinity'],'threads':2,'python':env['python'],'n':N,'repeats':REPS,'block':BLOCK,'models':NAMES,'seed':42,'adaptive_rule':'PCA160, target-related, confidence<.65,k7','original_test_used':False,'professor_test_used':False}
 if (D/'protocol.json').exists():assert json.loads((D/'protocol.json').read_text())==contract,'environment/protocol changed; use new output'
 else:atomic(D/'protocol.json',contract)
 ev('START',contract=contract)
 m=joblib.load(root/'knn/model.joblib');x=m._fit_X;y=m.classes_[m._y];assert x.shape==(113920,1108)
 raw=np.load(root/'kit/handmade_validation_1280.npz')['X'].reshape(-1,784);assert len(raw)==N
 pc=PCA(n_components=512,svd_solver='covariance_eigh').fit(x);xt=pc.transform(x);ms={}
 for dim in [128,160]:ms[dim]=KNeighborsClassifier(n_neighbors=3,weights='distance',metric='euclidean',algorithm='brute',n_jobs=2).fit(np.ascontiguousarray(xt[:,:dim]),y)
 del xt
 expected={n:np.load(root/('KNN_STEP00_frozen_checkpoint_pred.npy' if n=='baseline' else 'KNN_STEP01_PCA128_pred.npy' if n=='PCA128' else 'KNN_STEP02_PCA160_pred.npy')) for n in NAMES[:3]}
 def infer(name,img):
  h=f.hybrid(img.reshape(1,-1))
  if name=='baseline':return int(m.predict(h)[0])
  dim=128 if name=='PCA128' else 160;q=np.ascontiguousarray(pc.transform(h)[:,:dim]);return adaptive(ms[160],q) if 'adaptive' in name else int(ms[dim].predict(q)[0])
 # Batch reference for adaptive. This is not part of timed calls.
 vv=pc.transform(np.load(root/'dev_features.npy'))[:,:160];dist,idx=ms[160].kneighbors(np.ascontiguousarray(vv),n_neighbors=7);labs=y[idx];p=[]
 for d,l in zip(dist,labs):
  s=votes(d,l,3);p3=int(s.argmax());q7=int(votes(d,l,7).argmax());p.append(q7 if s.max()/max(s.sum(),1e-12)<.65 and (p3 in T or q7 in T) else p3)
 expected[NAMES[-1]]=np.asarray(p);vy=np.load(root/'kit/handmade_validation_1280.npz')['y'];assert (expected[NAMES[-1]]==vy).sum()==1185
 for img in raw[:16]:
  for name in NAMES:infer(name,img)
 ev('WARMUP_COMPLETE',n=16)
 count=0
 for rep in range(REPS):
  for start in range(0,N,BLOCK):
   fp=D/f'pass{rep+1:02d}_block{start//BLOCK+1:02d}.json'
   if fp.exists():continue
   if count>=a.max_blocks:break
   durations={n:[] for n in NAMES};wrong={n:0 for n in NAMES}
   for i in range(start,start+BLOCK):
    order=NAMES[(i+rep)%4:]+NAMES[:(i+rep)%4]
    for name in order:
     t=time.perf_counter_ns();pr=infer(name,raw[i]);durations[name].append((time.perf_counter_ns()-t)/1e6);wrong[name]+=int(pr!=expected[name][i])
   assert not any(wrong.values()),wrong
   block={'session':sid,'repeat':rep+1,'start':start,'n':BLOCK,'mean_ms':{n:float(np.mean(v)) for n,v in durations.items()},'sum_ms':{n:float(np.sum(v)) for n,v in durations.items()},'mismatches':wrong,'end_to_end_batch1':True};atomic(fp,block);ev('BLOCK_COMPLETE',repeat=rep+1,start=start,n=BLOCK,mean_ms=block['mean_ms'],mismatches=wrong);count+=1
  if count>=a.max_blocks:break
 blocks=[json.loads(p.read_text()) for p in D.glob('pass*_block*.json')];n=sum(b['n'] for b in blocks);assert n<=N*REPS
 met={'n_measured_per_model':n,'required_per_model':N*REPS,'completed_blocks':len(blocks),'required_blocks':N*REPS//BLOCK,'mean_ms':{name:sum(b['sum_ms'][name] for b in blocks)/n for name in NAMES} if n else {},'mismatches':{name:sum(b['mismatches'][name] for b in blocks) for name in NAMES},'sessions':sorted(set(b['session'] for b in blocks)),'formal_count_complete':n==N*REPS,'independent_of_local_svc_workload':'operator must ensure and record','no_independent_test':True};atomic(D/'summary.json',met);ev('COMPLETE' if n==N*REPS else 'PARTIAL',metrics=met)
if __name__=='__main__':
 with threadpool_limits(2):run()
