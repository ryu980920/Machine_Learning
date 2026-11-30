#!/usr/bin/env python3
"""Paired, private, end-to-end native SVC timing. Atomic blocks; no independent tests."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='2'
import argparse,sys,time,json,hashlib,uuid
from pathlib import Path
import numpy as np,joblib
from scipy.ndimage import label,distance_transform_edt
from threadpoolctl import threadpool_limits
p=argparse.ArgumentParser();p.add_argument('--private',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--candidate',type=Path,required=True);p.add_argument('--max-blocks',type=int,default=200);a=p.parse_args();root=a.private;out=a.out
sys.path.insert(0,str(root/'kit'));import final_benchmark as f

def digest(path):
 with path.open('rb') as fp:return hashlib.file_digest(fp,'sha256').hexdigest()
def atomic(path,obj):
 t=path.with_suffix(path.suffix+'.tmp');t.write_text(json.dumps(obj,indent=2,default=str)+'\n');t.replace(path)
def geometry_raw(raw):
 c,_=f.deskew(f.BatchedCoM().transform(np.asarray(raw,dtype=np.float32).reshape(-1,784)))
 z=[]
 for im in c.reshape(-1,28,28):
  b=im>=64;yy,xx=np.where(b);h=yy.max()-yy.min()+1 if len(yy) else 1;w=xx.max()-xx.min()+1 if len(xx) else 1
  bg,n=label(~b);border=np.unique(np.r_[bg[0],bg[-1],bg[:,0],bg[:,-1]]);holes=len(set(np.arange(1,n+1))-set(border));z.append([w/h,holes,b.mean()*4,np.mean(distance_transform_edt(b)[b]) if b.any() else 0,np.mean(np.abs(np.diff(b.astype(float),axis=0))),np.mean(np.abs(np.diff(b.astype(float),axis=1)))])
 z=np.asarray(z,np.float32);return z/np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-6)
def main():
 man=json.loads((a.candidate/'fit_manifest.json').read_text());name=man['condition'];D=out/'results'/('SVC_timing_'+name);D.mkdir(parents=True,exist_ok=True);sid=uuid.uuid4().hex
 bp=root/'svc_C2_G2_retrained.joblib';cp=a.candidate/'model.joblib';assert digest(cp)==man['checkpoint_sha256'];base=joblib.load(bp);ck=joblib.load(cp);cand=ck['model'];pc=ck.get('pca');g=man.get('geometry_weight');ids=man.get('geometry_feature_indices')
 def mix(h,raw):
  if pc is not None:return pc.transform(h)
  if g is None:return h
  gf=geometry_raw(raw)
  if ids is not None:
   gf=gf[:,ids];gf=gf/np.maximum(np.linalg.norm(gf,axis=1,keepdims=True),1e-6)
  return np.c_[np.sqrt(1-g)*h,np.sqrt(g)*gf]
 ev=f.environment();contract={'dataset_sha256':digest(root/'kit/handmade_validation_1280.npz'),'baseline_sha256':digest(bp),'candidate_sha256':digest(cp),'candidate':name,'cpu':ev['cpu'],'affinity':ev['cpu_affinity'],'versions':ev['versions'],'python':ev['python'],'threads':2,'n':1280,'repeats':5,'block':32,'original_test_used':False,'professor_test_used':False,'baseline_kind':'C2_G2 retrained; development and official correct count reproduced'}
 if (D/'protocol.json').exists():assert json.loads((D/'protocol.json').read_text())==contract
 else:atomic(D/'protocol.json',contract)
 def event(status,**kw):
  j={'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'family':'SVC','condition':name,'status':status,'session':sid,**kw};print(json.dumps(j,default=str),flush=True)
  with (out/'logs'/'svc_native_timing.jsonl').open('a') as fp:fp.write(json.dumps(j,default=str)+'\n');fp.flush();os.fsync(fp.fileno())
 raw=np.load(root/'kit/handmade_validation_1280.npz')['X'].reshape(-1,784);y=np.load(root/'kit/handmade_validation_1280.npz')['y'];v=np.load(root/'svc_dev_X.npy');ref0=np.load(root/'SVC_STEP00_C2_G2_pred.npy');ref1=cand.predict(mix(v,raw));assert (ref0==y).sum()==1209;assert (ref1==y).sum()==json.loads((out/'results'/('SVC-'+name)/'metrics.json').read_text())['correct']
 def infer(which,r):
  h=f.hybrid(r.reshape(1,-1));return int((base.predict(h) if which==0 else cand.predict(mix(h,r.reshape(1,-1))))[0])
 for r in raw[:16]:infer(0,r);infer(1,r)
 event('START',protocol=contract)
 refs=[ref0,ref1];count=0
 for rep in range(5):
  for start in range(0,1280,32):
   b=D/f'pass{rep+1:02d}_block{start//32+1:02d}.json'
   if b.exists():continue
   if count>=a.max_blocks:break
   dur=[[],[]];wrong=[0,0]
   for i in range(start,start+32):
    for j in ((0,1) if (i+rep)%2==0 else (1,0)):
     t=time.perf_counter_ns();pr=infer(j,raw[i]);dur[j].append((time.perf_counter_ns()-t)/1e6);wrong[j]+=int(pr!=refs[j][i])
   assert not any(wrong),wrong
   row={'session':sid,'repeat':rep+1,'start':start,'n':32,'sum_ms':dict(zip(['baseline',name],[float(sum(d)) for d in dur])),'mismatches':dict(zip(['baseline',name],wrong)),'end_to_end_batch1':True};atomic(b,row);event('BLOCK_COMPLETE',**row);count+=1
  if count>=a.max_blocks:break
 blocks=[json.loads(b.read_text()) for b in D.glob('pass*_block*.json')];n=sum(x['n'] for x in blocks);names=['baseline',name];mean={k:sum(x['sum_ms'][k] for x in blocks)/n for k in names};summary={'candidate':name,'n_measured_per_model':n,'required_per_model':6400,'completed_blocks':len(blocks),'mean_ms':mean,'increase_pct':(mean[name]/mean['baseline']-1)*100,'mismatches':{k:sum(x['mismatches'][k] for x in blocks) for k in names},'formal_count_complete':n==6400,'speed_preference_pass':mean[name]<=1.1*mean['baseline'] if n==6400 else None,'sessions':sorted(set(x['session'] for x in blocks)),'independent_of_other_local_workload':'operator must record'};atomic(D/'summary.json',summary);event('COMPLETE' if n==6400 else 'PARTIAL',metrics=summary)
if __name__=='__main__':
 with threadpool_limits(2):main()
