"""Training-only continuation; one condition per job, atomic checkpoint before reporting."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'): os.environ[k]='2'
import argparse,sys,time,json,hashlib,traceback,gc
from pathlib import Path
import numpy as np,joblib,sklearn
from sklearn.svm import SVC
from sklearn.decomposition import PCA
from scipy.ndimage import affine_transform,label,distance_transform_edt
from threadpoolctl import threadpool_limits
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'06_final_validation/scripts'))
import long_fit as f
CASES={'C2G2_SW1.5':('STEP09',1.5,1.,None,False),'C2G2_SW1.5_TW2':('STEP09',1.5,2.,None,False),'geometry_weight0.05':('STEP06',1.,1.,.05,False),'targeted_aspect_100_per_class':('STEP04',1.,1.,None,True)}
CASES.update({'geometry005_SW15':('STEP10',1.5,1.,.05,False),'geometry005_TW2':('STEP10',1.,2.,.05,False),'geometry005_SW15_TW2':('STEP10',1.5,2.,.05,False)})
CASES.update({'geometry_weight0.025':('STEP06',1.,1.,.025,False),'geometry_weight0.075':('STEP06',1.,1.,.075,False),'geometry_shape005':('STEP06',1.,1.,.05,False),'PCA160':('STEP07',1.,1.,None,False),'aspect_SW15':('STEP10',1.5,1.,None,True),'aspect_TW2':('STEP10',1.,2.,None,True),'aspect_SW15_TW2':('STEP10',1.5,2.,None,True),'aspect_geometry005':('STEP10',1.,1.,.05,True)})
def geometry_raw(raw):
 c,_=f.deskew(f.BatchedCoM().transform(np.asarray(raw,dtype=np.float32).reshape(-1,784)))
 z=[]
 for im in c.reshape(-1,28,28):
  b=im>=64; yy,xx=np.where(b); h=yy.max()-yy.min()+1 if len(yy) else 1; w=xx.max()-xx.min()+1 if len(xx) else 1
  bg,n=label(~b);border=np.unique(np.r_[bg[0],bg[-1],bg[:,0],bg[:,-1]]);holes=len(set(np.arange(1,n+1))-set(border))
  z.append([w/h,holes,b.mean()*4,np.mean(distance_transform_edt(b)[b]) if b.any() else 0,np.mean(np.abs(np.diff(b.astype(float),axis=0))),np.mean(np.abs(np.diff(b.astype(float),axis=1)))])
 z=np.asarray(z,np.float32);return z/np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-6)

def geometry_aug(typ,off,wr):
 # Return both hybrid and six shape features of the very same added images.
 ri=np.random.default_rng(42);xt=off['X_train'];yt=off['y_train'];ii=np.sort(np.concatenate([ri.choice(np.flatnonzero(yt==c),480,False) for c in range(16)]));hr=np.concatenate([wr[w]['X'] for w in f.W]);hy=np.concatenate([wr[w]['y'] for w in f.W]);hh=np.sort(np.concatenate([ri.choice(np.flatnonzero(hy==c),53,False) for c in range(16)]));pr=np.concatenate([xt[ii],hr[hh]]).reshape(-1,784);yy=np.r_[yt[ii],hy[hh]].astype(int);ri=np.random.default_rng(42);idx=np.sort(np.concatenate([ri.choice(np.flatnonzero(yy==c),100,False) for c in [11,12,13]]));added=[]
 for j,im in enumerate(pr[idx].reshape(-1,28,28)):
  mat=np.diag([1.,.86 if j%2 else 1.14]) if typ=='aspect' else np.array([[1.,0],[.12 if j%2 else -.12,1.]])
  added.append(affine_transform(im,mat,offset=np.array([13.5,13.5])-mat@np.array([13.5,13.5]),order=1,mode='constant',cval=0,prefilter=False))
 rr=np.asarray(added);return f.hybrid(rr),geometry_raw(rr),yy[idx]


def atomic_json(path,data):
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(data,indent=2,default=str)+'\n');tmp.replace(path)
def sha(path):
    with path.open('rb') as fp:return hashlib.file_digest(fp,'sha256').hexdigest()
def main(case,out):
    step,hw,tw,g,aspect=CASES[case];out.mkdir(parents=True,exist_ok=True)
    def event(status,**kw):
        r={'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'family':'SVC','step':step,'condition':case,'status':status,**kw}
        with (out/'events.jsonl').open('a') as fp:fp.write(json.dumps(r,default=str)+'\n');fp.flush();os.fsync(fp.fileno())
        print(json.dumps(r,default=str),flush=True)
    path=out/'model.joblib';mp=out/'fit_manifest.json'
    if path.exists() and mp.exists():
        man=json.loads(mp.read_text())
        if man.get('checkpoint_sha256')==sha(path) and man.get('condition')==case:
            event('RESUME_VERIFIED',checkpoint_sha256=man['checkpoint_sha256']);return
    try:
        assert sklearn.__version__=='1.8.0'
        assert not (f.BASE/'handmade_validation_1280.npz').exists()
        assert not (f.BASE/'development/handmade_validation_1280.npz').exists()
        cfg={'condition':case,'step':step,'C':2.,'gamma_multiplier':2.,'handmade_weight':hw,'target_weight':tw,'geometry_weight':g,'aspect_augmentation':aspect,'seed':42,'threads':2,'private_development_used':False,'original_test_used':False,'professor_test_used':False,'automatic_adoption':False}
        atomic_json(out/'config.json',cfg);event('START',config=cfg)
        t=time.perf_counter();off,wr=f.read_training();assert not any('test' in k.lower() for k in off)
        raw=np.concatenate([wr[w]['X'] for w in f.W]);ry=np.concatenate([wr[w]['y'] for w in f.W]);wid=np.repeat(np.asarray(f.W),640)
        ix=f.balanced_nested_indices(wid,ry,seed=f.HAND_SEED)[100]
        rng=np.random.default_rng(f.TARGET_SEED);tg=np.sort(np.concatenate([rng.permutation(np.flatnonzero((wid==w)&(ry==c)))[:20] for w in f.W for c in f.TARGET_CLASSES]))
        def raw_aug(i,seed):
            r,_=f.size_jitter(raw,i,seed=seed);z,_=f.knn_stroke(r,strength=f.AUG_STRENGTH);return z
        groups=[off['X_train'],raw,raw_aug(ix,f.HAND_SEED+100),raw_aug(tg,f.TARGET_SEED+1000)]
        y=np.r_[off['y_train'],ry,ry[ix],ry[tg]].astype(int);assert len(y)==82080
        shape_subset=case=='geometry_shape005'
        pca_dim=160 if case=='PCA160' else None
        cfg.update(geometry_feature_indices=[0,1,2] if shape_subset else None,pca_dims=pca_dim)
        def selected(z):
            if not shape_subset:return z
            z=z[:,[0,1,2]]
            return z/np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-6)
        dims=1111 if shape_subset else 1114 if g is not None else 1108
        extra,ey=None,None
        if aspect:
            extra,eg,ey=geometry_aug('aspect',off,wr);y=np.r_[y,ey];assert len(y)==82380
            if g is not None:extra=np.c_[np.sqrt(1-g)*extra,np.sqrt(g)*selected(eg)]
        x=np.lib.format.open_memmap(f.BASE/'features.npy',mode='w+',dtype=np.float64 if g is not None else np.float32,shape=(len(y),dims))
        k=0;sums=ss=0.
        for group in groups:
            for i in range(0,len(group),1024):
                q=group[i:i+1024];h=f.hybrid(q)
                z=np.c_[np.sqrt(1-g)*h,np.sqrt(g)*selected(geometry_raw(q))] if g is not None else h
                x[k:k+len(z)]=z;k+=len(z)
                if g is not None:
                    sums+=float(z.sum(dtype=np.float64));ss+=float(np.square(z,dtype=np.float64).sum())
        if extra is not None:
            x[k:k+len(extra)]=extra;k+=len(extra)
            if g is not None:sums+=float(extra.sum(dtype=np.float64));ss+=float(np.square(extra,dtype=np.float64).sum())
        assert k==len(y);x.flush()
        pc=None
        if pca_dim is not None:
            pc=PCA(n_components=pca_dim,svd_solver='covariance_eigh').fit(x)
            x=pc.transform(x);dims=pca_dim
            cfg['explained_variance']=float(pc.explained_variance_ratio_.sum())
        var=ss/x.size-(sums/x.size)**2 if g is not None else x.var()
        gamma=float(2/(dims*var))
        if g is None and not aspect and pca_dim is None:assert abs(gamma-2.5654337406158447)<1e-6,gamma
        weights=np.ones(len(y));weights[76800:82080]=hw;weights[76800:82080][np.isin(y[76800:82080],[11,12,13])]*=tw
        prep=time.perf_counter()-t;cfg.update(gamma=gamma,training_rows=len(y),dims=dims,dtype=str(x.dtype),training_prepare_s=prep)
        atomic_json(out/'config.json',cfg);event('FEATURES_READY',training_rows=len(y),dims=dims,gamma=gamma,prep_s=prep)
        m=SVC(C=2.,gamma=gamma,cache_size=200);t=time.perf_counter();m.fit(x,y,sample_weight=weights);fit=time.perf_counter()-t
        tmp=path.with_suffix('.joblib.tmp');joblib.dump({'model':m,'pca':pc,'params':cfg},tmp,compress=3);tmp.replace(path)
        manifest={**cfg,'fit_s':fit,'training_time_s':prep+fit,'checkpoint_sha256':sha(path),'checkpoint_bytes':path.stat().st_size,'environment':f.environment(),'status':'FIT_COMPLETE_PRIVATE_EVALUATION_PENDING'}
        atomic_json(mp,manifest);event('CHECKPOINT_SAVED',fit_s=fit,checkpoint_sha256=manifest['checkpoint_sha256'])
        del m,x,groups;gc.collect()
        check=joblib.load(path);assert np.array_equal(check['model'].classes_,np.arange(16))
        event('COMPLETE',status_detail='fit only; private development and official validation pending')
    except BaseException as e:
        event('ERROR',error=repr(e),traceback=traceback.format_exc());raise
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--case',required=True,choices=CASES);p.add_argument('--out',required=True,type=Path);a=p.parse_args()
    with threadpool_limits(2):main(a.case,a.out)
