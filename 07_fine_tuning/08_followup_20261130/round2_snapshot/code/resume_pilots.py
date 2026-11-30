#!/usr/bin/env python3
"""Actual follow-up experiments; private input paths provided via --private.
No test data read. Full baseline and candidates are separated from pilots.
Each condition appends an event at start, end or error and exports aggregate metrics.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'): os.environ[key]='2'
import argparse, sys, time, json, traceback, hashlib, gc, csv, platform
from pathlib import Path
import numpy as np, joblib
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.decomposition import PCA
from sklearn.metrics import confusion_matrix,precision_recall_fscore_support
from scipy.ndimage import affine_transform, grey_erosion,grey_dilation,label,distance_transform_edt
from threadpoolctl import threadpool_limits
from sklearn import __version__ as sklearn_version
P=argparse.ArgumentParser();P.add_argument('--private',type=Path,required=True);P.add_argument('--out',type=Path,required=True);P.add_argument('--family',choices=['KNN','SVC'],required=True);P.add_argument('--mode',choices=['core','pilot','promote'],required=True);P.add_argument('--official',action='store_true'); a=P.parse_args()
root=a.private.resolve();out=a.out.resolve();(out/'results').mkdir(parents=True,exist_ok=True);(out/'logs').mkdir(exist_ok=True)
sys.path.insert(0,str(root/'kit'));import final_benchmark as f
F=a.family; L='0123456789ABCDEF'; rng=np.random.default_rng(42)
# Explicitly access only the development-only archives; prohibit Test fields.
off,wr=f.read_training();assert set(off).issuperset({'X_train','y_train','X_val','y_val'}); assert not any('test' in k.lower() for k in off)
V=np.load(root/'kit/handmade_validation_1280.npz',allow_pickle=False);rawv=V['X'].reshape(-1,784);vy=V['y'].astype(int);assert len(vy)==1280
oy=off['y_val'].astype(int);assert len(oy)==19200
log=out/'logs'/f'{F}_{a.mode}.jsonl'
def event(step,condition,status,**extra):
    row={'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'family':F,'mode':a.mode,'step':step,'condition':condition,'status':status,**extra}
    with log.open('a') as s:s.write(json.dumps(row,ensure_ascii=False,default=str)+'\n')
    print(json.dumps(row,ensure_ascii=False,default=str),flush=True)
def metrics(p):
    pp,rr,ff,s=precision_recall_fscore_support(vy,p,labels=np.arange(16),zero_division=0);cm=confusion_matrix(vy,p,labels=np.arange(16));return {'correct':int(np.sum(p==vy)),'accuracy':float(np.mean(p==vy)),'macro_precision':float(pp.mean()),'macro_recall':float(rr.mean()),'macro_f1':float(ff.mean()),'class_correct':dict(zip(L,np.diag(cm).astype(int).tolist())), 'target_correct':int(np.diag(cm)[[11,12,13]].sum()),'cm':cm,'per_class':np.column_stack([pp,rr,ff,s])}
def record(step,name,scope,p,base,**extra):
    m=metrics(p); cm=m.pop('cm');pc=m.pop('per_class');b=metrics(base) if base is not None else None
    if b:
      m.update(corrected=int(((base!=vy)&(p==vy)).sum()),regressed=int(((base==vy)&(p!=vy)).sum()),protected_pass=all(m['class_correct'][c]>=b['class_correct'][c]-2 for c in '086'),target_pass=m['target_correct']>b['target_correct'],development_gate=m['correct']>b['correct'] and m['macro_precision']>=b['macro_precision'] and m['macro_f1']>b['macro_f1'] and all(m['class_correct'][c]>=b['class_correct'][c]-2 for c in '086') and m['target_correct']>b['target_correct'])
    d=out/'results'/F/step/name;d.mkdir(parents=True,exist_ok=True)
    result={'family':F,'step':step,'condition':name,'scope':scope,'seed':42,'threads':2,'dev_n':1280,'original_test_used':False,'professor_test_used':False,'automatic_adoption':False,**m,**extra}; (d/'metrics.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
    np.savetxt(d/'confusion_matrix.csv',cm,fmt='%d',delimiter=',',header=','.join(L),comments='');
    with (d/'per_class.csv').open('w') as s:
        w=csv.writer(s);w.writerow(['class','precision','recall','f1','support']);w.writerows([[c,*row] for c,row in zip(L,pc)])
    np.save(root/f'{F}_{step}_{name}_pred.npy',p)
    event(step,name,'COMPLETE',**{k:v for k,v in result.items() if k not in ['family','step','condition']});return result
def run(step,name,fun):
    event(step,name,'START')
    try:return fun()
    except Exception as e:event(step,name,'ERROR',error=repr(e),traceback=traceback.format_exc());return None

def knn(x,y):return KNeighborsClassifier(n_neighbors=3,weights='distance',metric='euclidean',algorithm='brute',n_jobs=2).fit(x,y)
def bench_screen(model,transform,raw,n=16,repeats=1):
    # Deliberately labeled screen; not a replacement for official 1280x5.
    for img in raw[:2]: model.predict(transform(img.reshape(1,-1)))
    all_ms=[]
    for r in range(repeats):
      t=time.perf_counter()
      for img in raw[:n]:model.predict(transform(img.reshape(1,-1)))
      all_ms.append((time.perf_counter()-t)*1000/n)
    return all_ms

def knn_core():
    model=joblib.load(root/'knn/model.joblib');x=model._fit_X;y=model.classes_[model._y];assert x.shape==(113920,1108)
    v=f.hybrid(rawv);o=None;t=time.perf_counter();base=model.predict(v);elapsed=time.perf_counter()-t;assert int((base==vy).sum())==1182
    run('STEP00','frozen_checkpoint',lambda:record('STEP00','frozen_checkpoint','FULL_DEV',base,None,training_rows=len(y),dims=x.shape[1],batched_predict_s=elapsed,checkpoint_sha256=hashlib.file_digest(open(root/'knn/model.joblib','rb'),'sha256').hexdigest(),official_status='historical 18856; not re-run in this condition'))
    t=time.perf_counter();pca=PCA(n_components=512,svd_solver='covariance_eigh').fit(x);pca_fit=time.perf_counter()-t;xt=pca.transform(x);vt=pca.transform(v);event('STEP01','PCA512_basis','COMPLETE',fit_s=pca_fit,training_rows=len(y),explained_variance=float(pca.explained_variance_ratio_.sum()))
    def pcacond(d,step):
       def go():
         t=time.perf_counter();m=knn(np.ascontiguousarray(xt[:,:d]),y);fit=time.perf_counter()-t;t=time.perf_counter();p=m.predict(np.ascontiguousarray(vt[:,:d]));elapsed=time.perf_counter()-t
         return record(step,f'PCA{d}','FULL_DEV',p,base,training_rows=len(y),dims=d,pca_fit_s=pca_fit,knn_fit_s=fit,batched_predict_s=elapsed,explained_variance=float(pca.explained_variance_ratio_[:d].sum()),official_status='not run; candidate not yet approved',timing_scope='batch evaluation; not formal latency')
       return run(step,f'PCA{d}',go)
    for d in [128,96,160,192]:pcacond(d,'STEP01' if d==128 else 'STEP02')
    # One 16-image exact batch-one screen each; 1280x5 remains separate.
    def timing():
        m=knn(np.ascontiguousarray(xt[:,:128]),y)
        b=bench_screen(model,f.hybrid,rawv);p=bench_screen(m,lambda q:np.ascontiguousarray(pca.transform(f.hybrid(q))[:,:128]),rawv)
        event('STEP01','matched_latency_screen','COMPLETE',n=16,repeats=1,batch=1,baseline_ms=b,pca128_ms=p,formal_1280x5_complete=False,concurrent_workload=True)
    run('STEP01','matched_latency_screen',timing)
    # adaptive on full original feature space: weight shares from 3 neighbors;
    # query 9 once, only expand where confidence below fixed thresholds.
    def adaptive():
        t=time.perf_counter();dist,idx=model.kneighbors(v,n_neighbors=9);dur=time.perf_counter()-t;labels=y[idx]
        def votes(k):
          d=dist[:,:k];w=np.divide(1,d,out=np.zeros_like(d),where=d!=0);z=(d==0).any(axis=1);w[z]=(d[z]==0);s=np.zeros((len(vy),16));np.add.at(s,(np.arange(len(vy))[:,None],labels[:,:k]),w);return s
        s=votes(3);p3=s.argmax(1);assert np.array_equal(p3,base);confidence=s.max(1)/np.maximum(s.sum(1),1e-12)
        for threshold in [.55,.65,.75]:
          for k in [5,7,9]:
            q=p3.copy();mask=confidence<threshold;q[mask]=votes(k).argmax(1)[mask];record('STEP09',f'conf{threshold}_k{k}','FULL_DEV',q,base,training_rows=len(y),queried_neighbors=9,adaptive_rows=int(mask.sum()),neighbor_query_s=dur,official_status='not run pending gate')
    run('STEP09','adaptive_grid',adaptive)
    def whiten():
      t=time.perf_counter();z=xt[:,:128]/np.sqrt(np.maximum(pca.explained_variance_[:128],1e-10));q=vt[:,:128]/np.sqrt(np.maximum(pca.explained_variance_[:128],1e-10));m=knn(np.ascontiguousarray(z),y);p=m.predict(np.ascontiguousarray(q));return record('STEP10','PCA128_whiten','FULL_DEV',p,base,training_rows=len(y),dims=128,elapsed_s=time.perf_counter()-t)
    run('STEP10','PCA128_whiten',whiten)
    del xt,vt,pca;gc.collect()
    for pw in [.15,.25,.30]:
      def go(pw=pw):
        # Pixel/HOG reweight only; .20 is original, .10/.35/.50 historically tested.
        t=time.perf_counter();w=np.r_[np.full(784,np.sqrt(pw/.2)),np.full(324,np.sqrt((1-pw)/.8))].astype(np.float32);m=knn(x*w,y);p=m.predict(v*w);return record('STEP10',f'block_distance_pixel{pw}','FULL_DEV',p,base,training_rows=len(y),elapsed_s=time.perf_counter()-t)
      run('STEP10',f'block_distance_pixel{pw}',go)
    for frac in [.5,.75]:
      def go(frac=frac):
        ri=np.random.default_rng(42);ind=np.sort(np.concatenate([ri.choice(np.flatnonzero(y==c),int((y==c).sum()*frac),replace=False) for c in range(16)]));t=time.perf_counter();m=knn(x[ind],y[ind]);p=m.predict(v);return record('STEP11',f'stratified_keep{frac}','FULL_DEV',p,base,training_rows=len(ind),elapsed_s=time.perf_counter()-t)
      run('STEP11',f'stratified_keep{frac}',go)

def svc_core():
    # Full exact approved recipe: gamma=2 * scale from full training matrix.
    t=time.perf_counter()
    # Memory-bounded equivalent of the original recipe: split only the independent
    # per-image feature transform, not the seeded augmentation or training order.
    raw=np.concatenate([wr[w]['X'] for w in f.W]);ry=np.concatenate([wr[w]['y'] for w in f.W]);wid=np.repeat(np.asarray(f.W),640)
    ix=f.balanced_nested_indices(wid,ry,seed=f.HAND_SEED+f.FULL_WRITER_OFFSET)[100]
    r=np.random.default_rng(f.TARGET_SEED+f.FULL_WRITER_OFFSET);tg=[]
    for w in f.W:
      for c in f.TARGET_CLASSES:tg.append(r.permutation(np.flatnonzero((wid==w)&(ry==c)))[:20])
    tg=np.sort(np.concatenate(tg));x=np.empty((82080,1108),dtype=np.float32);y=np.r_[off['y_train'],ry,ry[ix],ry[tg]]
    for start in range(0,76800,2048):x[start:min(start+2048,76800)]=f.hybrid(off['X_train'][start:start+2048])
    x[76800:79360]=f.hybrid(raw);x[79360:81920]=f.hand_aug(raw,ix,f.HAND_SEED+f.FULL_WRITER_OFFSET+100);x[81920:]=f.hand_aug(raw,tg,f.TARGET_SEED+f.FULL_WRITER_OFFSET+1000)
    prep=time.perf_counter()-t;assert x.shape==(82080,1108);event('STEP00','SVC_chunked_feature_rebuild','COMPLETE',prep_s=prep,rows=len(y),gamma_scale=float(1/(x.shape[1]*x.var())))
    np.save(root/'svc_X.npy',x);np.save(root/'svc_y.npy',y);v=f.hybrid(rawv);np.save(root/'svc_dev_X.npy',v)
    def go():
        gamma=float(2/(x.shape[1]*x.var()));assert abs(gamma-2.5654337406158447)<1e-5
        m=SVC(C=2,gamma=gamma,cache_size=200);t=time.perf_counter();m.fit(x,y,sample_weight=np.ones(len(y)));fit=time.perf_counter()-t;event('STEP00','C2_G2','FIT_COMPLETE',fit_s=fit,gamma=gamma)
        # Same pickle compression as approved; equality checked, not assumed.
        path=root/'svc_C2_G2_retrained.joblib';joblib.dump(m,path,compress=3);sha=hashlib.file_digest(open(path,'rb'),'sha256').hexdigest();t=time.perf_counter();p=m.predict(v);dur=time.perf_counter()-t
        rec=record('STEP00','C2_G2','FULL_DEV',p,None,training_rows=len(y),prep_s=prep,fit_s=fit,batched_predict_s=dur,gamma=gamma,checkpoint_sha256=sha,hash_matches_approved=sha=='f88be338da4065315d943ca4150b5a425c24adf63733fada7da212c837ae4398',baseline_correct_matches=int((p==vy).sum())==1209,official_status='not run yet')
        return rec
    run('STEP00','C2_G2',go)

# Generalized exact HOG formula (same gradients, bin interpolation and L2-Hys
# as original code); only cell/block/bin counts change. Verify baseline equivalence.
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
def pilots():
    # New pilot uses all four writers (original training only), deterministic
    # stratified 7680 official + 848 handmade rows, same subset for all candidates.
    # Not historical pilot identity: compare to newly run pilot baseline only.
    ri=np.random.default_rng(42);xt=off['X_train'];yt=off['y_train'];inds=np.sort(np.concatenate([ri.choice(np.flatnonzero(yt==c),480,False) for c in range(16)]));raw=np.concatenate([wr[w]['X'] for w in f.W]);yl=np.concatenate([wr[w]['y'] for w in f.W]);hh=np.sort(np.concatenate([ri.choice(np.flatnonzero(yl==c),53,False) for c in range(16)]));praw=np.concatenate([xt[inds],raw[hh]]).reshape(-1,784);y=np.r_[yt[inds],yl[hh]].astype(int);assert len(y)==8528
    ct=center(praw);cv=center(rawv);x=feat(ct);v=feat(cv);assert np.allclose(v,f.hybrid(rawv),atol=2e-6);gbase=float(1/(x.shape[1]*x.var()));base=np.load(root/f'{F}_STEP00_pilot_control_pred.npy') if F=='SVC' and (root/'SVC_STEP00_pilot_control_pred.npy').exists() else None
    def evaluate(step,name,xx,vv,yy=y,C=2,gm=2,weights=None,params=None):
      if F=='SVC' and (out/'results'/F/step/name/'metrics.json').exists():
        event(step,name,'RESUME_SKIP_ALREADY_COMPLETE');return json.loads((out/'results'/F/step/name/'metrics.json').read_text())
      def go():
        nonlocal base
        t=time.perf_counter();model=knn(xx,yy) if F=='KNN' else SVC(C=C,gamma=float(gm/(xx.shape[1]*xx.var())),cache_size=200).fit(xx,yy,sample_weight=weights);fit=time.perf_counter()-t;t=time.perf_counter();p=model.predict(vv);dur=time.perf_counter()-t
        if base is None:base=p.copy()
        return record(step,name,'NEW_STRATIFIED_PILOT_8528_BASE',p,base if name!='pilot_control' else None,training_rows=len(yy),dims=xx.shape[1],fit_s=fit,batched_predict_s=dur,params=params or {},C=C if F=='SVC' else None,gamma_multiplier=gm if F=='SVC' else None,official_status='pilot only; official validation not executed',promotion='requires full experiment and approved guardrails')
      return run(step,name,go)
    evaluate('STEP00','pilot_control',x,v)
    if base is None:raise RuntimeError('pilot control failed')
    if F=='SVC':
      for C in [1.5,2.5,3,4]:evaluate('STEP01',f'C{C}_G2',x,v,C=C)
      for g in [1.5,2.5,3,4]:evaluate('STEP02',f'C2_G{g}',x,v,gm=g)
      # Prespecified local grid, not adaptive selection after evaluating validation.
      for C,g in [(2.5,2.5),(3,2.5),(3,3),(4,3),(4,4)]:evaluate('STEP03',f'C{C}_G{g}',x,v,C=C,gm=g)
    hs={'KNN':['STEP03','STEP04','STEP05','STEP06'],'SVC':['STEP05']*4}[F]
    for c,b,n in [(4,2,9),(14,2,9),(7,1,9),(7,3,9),(7,2,6),(7,2,12),(7,2,18)]:
      step=hs[0] if c!=7 else hs[1] if b!=2 else hs[2]
      name=f'HOG_c{c}_b{b}_o{n}'
      if F=='SVC' and (out/'results'/F/step/name/'metrics.json').exists():event(step,name,'RESUME_SKIP_ALREADY_COMPLETE');continue
      evaluate(step,name,feat(ct,c,b,n),feat(cv,c,b,n),params={'cell':c,'block':b,'orientations':n})
    if F=='KNN':
      a1=unit(np.c_[hog_custom(ct,4,2,9),hog_custom(ct)]);a2=unit(np.c_[hog_custom(cv,4,2,9),hog_custom(cv)]);evaluate(hs[3],'HOG_multiscale_4_7',f.hybrid_features(ct,a1,.2),f.hybrid_features(cv,a2,.2))
      evaluate('STEP08','stroke_normalization_20pct',feat(normstroke(ct)),feat(normstroke(cv)))
    # Nonidentical augmentation: targeted aspect/shear; transform train-only.
    targets=[11,12,13,5] if F=='KNN' else [11,12,13];st='STEP07' if F=='KNN' else 'STEP04'
    for typ in ['aspect','shear']:
      ind=np.flatnonzero(np.isin(y,targets));ri=np.random.default_rng(42);ind=np.sort(np.concatenate([ri.choice(ind[y[ind]==c],min(100,(y[ind]==c).sum()),False) for c in targets]));added=[]
      for j,im in enumerate(praw[ind].reshape(-1,28,28)):
        mat=np.diag([1.,.86 if j%2 else 1.14]) if typ=='aspect' else np.array([[1.,0],[.12 if j%2 else -.12,1.]])
        added.append(affine_transform(im,mat,offset=np.array([13.5,13.5])-mat@np.array([13.5,13.5]),order=1,mode='constant',cval=0,prefilter=False))
      z=f.hybrid(np.asarray(added));evaluate(st,f'targeted_{typ}_100_per_class',np.r_[x,z],v,np.r_[y,y[ind]],params={'target_classes':[L[c] for c in targets],'extra_rows':len(ind)})
    if F=='SVC':
      for weight in [.05,.10]:
        xx=np.c_[np.sqrt(1-weight)*x,np.sqrt(weight)*shape_features(ct)];vv=np.c_[np.sqrt(1-weight)*v,np.sqrt(weight)*shape_features(cv)];evaluate('STEP06',f'geometry_weight{weight}',xx,vv)
      pc=PCA(n_components=256,svd_solver='covariance_eigh').fit(x);xx=pc.transform(x);vv=pc.transform(v)
      for d in [64,128,192,256]:evaluate('STEP07',f'PCA{d}',np.ascontiguousarray(xx[:,:d]),np.ascontiguousarray(vv[:,:d]))
      for frac in [.5,.75]:
        ri=np.random.default_rng(42);ind=np.sort(np.concatenate([ri.choice(np.flatnonzero(y==c),int((y==c).sum()*frac),False) for c in range(16)]));evaluate('STEP08',f'keep{frac}',x[ind],v,y[ind])
      # Full combinations are not a pilot; must use full training after C2_G2 baseline.
    elif F=='KNN':
      # Class votes: fixed training-only weights; actual pilot neighbor scores.
      m=knn(x,y);d,i=m.kneighbors(v,n_neighbors=3);ww=np.divide(1,d,out=np.zeros_like(d),where=d!=0);z=(d==0).any(1);ww[z]=(d[z]==0);sc=np.zeros((len(vy),16));np.add.at(sc,(np.arange(len(vy))[:,None],y[i]),ww)
      for factor in [1.1,1.25,1.5]:
        ss=sc.copy();ss[:,targets]*=factor;record('STEP11',f'target_vote{factor}','NEW_STRATIFIED_PILOT_8528_BASE',ss.argmax(1),base,training_rows=len(y),params={'target_classes':[L[c] for c in targets],'factor':factor},official_status='pilot only')

def knn_promote():
    # Rebuild exact original augmented rows from private training archives, in
    # original order. Verify original feature matrix against frozen KNN before
    # any full feature variant. Batch preprocessing does not change per-row math.
    from final_knn_normal import sample_balanced, select_extra, BASE_FRACTION, STROKE_STRENGTH, ADDITIONAL_COUNT, WEAK_LABELS, SEED
    event('STEP12','raw_rebuild','START'); t=time.perf_counter();raw=off['X_train'];y=off['y_train'];sel=sample_balanced(y,fraction=BASE_FRACTION,seed=SEED);sz,_=f.size_jitter(raw,sel,seed=SEED);aug,_=f.knn_stroke(sz,strength=STROKE_STRENGTH);del sz
    extra=select_extra(y,sel,ADDITIONAL_COUNT,[L.index(c) for c in WEAK_LABELS],seed=SEED+142);sz,_=f.size_jitter(raw,extra,seed=SEED+140);ex,_=f.knn_stroke(sz,strength=STROKE_STRENGTH);del sz
    hraw=np.concatenate([wr[w]['X'] for w in f.W]);hy=np.concatenate([wr[w]['y'] for w in f.W]);wid=np.repeat(np.asarray(f.W),640);ix=f.balanced_nested_indices(wid,hy,seed=f.HAND_SEED+f.FULL_WRITER_OFFSET);allidx=ix[100];q=ix[25];r=np.setdiff1d(ix[50],q,assume_unique=True);sz,_=f.size_jitter(hraw,allidx,seed=f.HAND_SEED+f.FULL_WRITER_OFFSET+100);ha,_=f.knn_stroke(sz,strength=f.AUG_STRENGTH);del sz
    pieces=[raw,aug,ex,hraw,ha,hraw[q],ha[r]];yy=np.r_[y,y[sel],y[extra],hy,hy[allidx],hy[q],hy[allidx][r]].astype(int);assert len(yy)==113920
    model=joblib.load(root/'knn/model.joblib'); assert np.array_equal(yy,model.classes_[model._y]);c=np.empty((len(yy),784),np.float32);start=0;max_diff=0.;mismatch=0
    for part in pieces:
      for j in range(0,len(part),1024):
        z=center(part[j:j+1024]);n=len(z);c[start:start+n]=z;old=model._fit_X[start:start+n];new=feat(z);max_diff=max(max_diff,float(np.max(np.abs(old-new))));mismatch+=int(np.count_nonzero(np.max(np.abs(old-new),axis=1)>2e-6));start+=n
    assert start==len(yy);event('STEP12','raw_rebuild','COMPLETE',elapsed_s=time.perf_counter()-t,max_abs_feature_difference=max_diff,rows_above_2e6=mismatch,rows=start);assert mismatch==0
    base=np.load(root/'KNN_STEP00_frozen_checkpoint_pred.npy');cv=center(rawv);del model,pieces,aug,ex,ha,hraw;gc.collect()
    # Promote only the two pilot accuracy/precision/F1/target/protected passes.
    def build(stroke,block):
      a=np.empty((len(yy),1108),np.float32)
      for j in range(0,len(c),1024):
        z=c[j:j+1024];a[j:j+len(z)]=feat(normstroke(z) if stroke else z,block=block)
      return a,feat(normstroke(cv) if stroke else cv,block=block)
    passed=[]
    for stroke,block,name,step in [(False,3,'HOG_block3_full','STEP04'),(True,2,'stroke_normalization_full','STEP08')]:
      def go(stroke=stroke,block=block,name=name,step=step):
        t=time.perf_counter();x,v=build(stroke,block);prep=time.perf_counter()-t;tt=time.perf_counter();m=knn(x,yy);fit=time.perf_counter()-tt;tt=time.perf_counter();p=m.predict(v);dur=time.perf_counter()-tt;rr=record(step,name,'FULL_DEV',p,base,training_rows=len(yy),dims=x.shape[1],prep_s=prep,fit_s=fit,batched_predict_s=dur,official_status='not run pending gate');return rr
      rr=run(step,name,go)
      if rr and rr['development_gate']:passed.append((stroke,block,name))
    # PCA160 passed all recorded accuracy metrics and official protection gate.
    # Combine with a full-stage development gate pass only; never promote a pilot alone.
    for stroke,block,name in passed:
      def go(stroke=stroke,block=block,name=name):
        t=time.perf_counter();x,v=build(stroke,block);pc=PCA(n_components=160,svd_solver='covariance_eigh').fit(x);xx=pc.transform(x);vv=pc.transform(v);del x;gc.collect();m=knn(xx,yy);p=m.predict(vv);return record('STEP12',name+'_PCA160','FULL_DEV',p,base,training_rows=len(yy),dims=160,elapsed_s=time.perf_counter()-t,official_status='not run pending gate')
      run('STEP12',name+'_PCA160',go)
    if not passed:event('STEP12','combination','SKIPPED',reason='No second full development gate pass; do not combine failed or pilot-only conditions')

with threadpool_limits(limits=2):
    event('RUN','environment','START',python=platform.python_version(),sklearn=sklearn_version,affinity=sorted(os.sched_getaffinity(0)),seed=42,threads=2,official_flag=a.official)
    if a.mode=='core':knn_core() if F=='KNN' else svc_core()
    elif a.mode=='pilot':pilots()
    elif F=='KNN':knn_promote()
    else:raise ValueError('No SVC promotion selected')
    event('RUN','all_in_mode','COMPLETE')
