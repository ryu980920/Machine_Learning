#!/usr/bin/env python3
"""Frozen 10-model benchmark, full 4-cohort Combined refit, no hyperparameter search.
Run from the exported development-source bundle. No Original Test arrays available.
The 1,280 Validation images are read only in evaluate(), after the model is serialized.
Original source functions are imported; the only new augmentation rules extend 3 to 4 cohorts.
"""
import os
for _k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[_k]='2'
import argparse,csv,gc,hashlib,json,platform,sys,time,warnings,importlib.metadata
from pathlib import Path
from contextlib import redirect_stdout
import numpy as np
import joblib
import sklearn
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.metrics import confusion_matrix,precision_recall_fscore_support
from sklearn.base import clone
from threadpoolctl import threadpool_limits,threadpool_info
from skimage.feature import hog
BASE=Path(__file__).resolve().parent
ROOT=BASE/'sources'
for p in ('05_model_optimize/MLP/Normal/scripts','05_model_optimize/MLP/Combined/scripts','05_model_optimize/KNN/Normal/scripts','05_model_optimize/KNN/Combined/scripts','05_model_optimize/SVC/Normal/scripts','05_model_optimize/SVC/Combined/scripts','05_model_optimize/Extra_Trees/Normal/scripts','03_experiments/model_optimization'):
    sys.path.insert(0,str(ROOT/p))
from exp006_size_com_comparison import process,PixelScaler255
from exp_cmb005_balanced_scale_stroke import prepareraw
from exp016_high_fraction_grid import nested_subset,scale_base,stroke_jitter as mlp_stroke
from exp014_balanced_augmentation import balanced_indices
from EXP004_KNN_Normal_CoM import BatchedCoM
from EXP011_KNN_Normal_Deskew import deskew,test_deskew
from EXP012_KNN_Normal_HOG import hog_features,hybrid_features,test_hog
from final_knn_normal import assemble_training
from EXP007_KNN_Normal_Augmentation import size_jitter,stroke_jitter as knn_stroke
from EXP_CMB_003_KNN_Combined_Handmade_Augmentation import balanced_nested_indices,SEED as HAND_SEED,AUG_STRENGTH
from EXP_CMB_002_KNN_Combined_Optimized import fresh_knn
from EXP_001_SVC_Normal_Baseline import baseline as svc_baseline
from EXP_CMB_005_SVC_Combined_Targeted_DB_Augmentation import TARGET_CLASSES,TARGET_SEED
from run_extra_trees import extract as et_extract
LABELS='0123456789ABCDEF'; W=(41,42,43,44); SEED=42
# 0 is a fixed sentinel replacing the original heldout offset when ALL 4 cohorts train.
FULL_WRITER_OFFSET=0
MODELS=['MLP_Normal','MLP_Combined','SVC_Normal','SVC_Combined','KNN_Normal','KNN_Combined','HGB_Normal','HGB_Combined','ExtraTrees_Normal','ExtraTrees_Combined']
COUNTS=dict(zip(MODELS,(76800,79360,76800,82080,107520,113920,76800,79360,76800,79360)))
CONFIG={
 'seed':SEED,'threads':2,'mode':'B_all_4_training_cohorts','source_main':'476672f224a3cb5e7b652af4841626bdced46c69','source_extra_trees':'ec30f7fd4a97de9f8336df2eef6a52b394c810c0',
 'source_audit_run':45775698001,'handmade_full_seed_offset':FULL_WRITER_OFFSET,'handmade_augmentation_seed_base':HAND_SEED,'svc_target_seed_base':TARGET_SEED,
 'models':{
 'MLP_Normal':{'recipe':'EXP017 slot1_alpha_up','hidden':[256,128],'alpha':.03,'batch':200,'learning_rate':.001,'max_iter':200,'early_stopping':False,'official_aug':'80% size, stroke .14, replacement, CoM'},
 'MLP_Combined':{'recipe':'CMB011/base','hidden':[256],'alpha':.0001,'batch':128,'learning_rate':.001,'max_iter':200,'early_stopping':False,'official_aug':'30% size, stroke .28, replacement, CoM','handmade':'2560 original CoM; exclude extra 480'},
 'SVC_Normal':{'recipe':'EXP007 hybrid','C':1.,'gamma':'scale','kernel':'rbf','cache_MB':200,'feature':'CoM, deskew, pixel:HOG .2:.8'},
 'SVC_Combined':{'recipe':'CMB005 extra20','C':1.,'gamma':'scale','kernel':'rbf','cache_MB':200,'feature':'CoM, deskew, pixel:HOG .2:.8','handmade':'2560 original + 2560 size/stroke .44 + 160 D/B (20 per class/cohort) size/stroke .44'},
 'KNN_Normal':{'recipe':'EXP014 targeted_10 / EXP015 k3 distance','k':3,'weights':'distance','metric':'euclidean','algorithm':'brute','feature':'CoM, deskew, pixel:HOG .2:.8','official_aug':'23040 base and 7680 targeted D/B/5/3; appended'},
 'KNN_Combined':{'recipe':'CMB005 pixel20 hog80, repeat_mixed_50','k':3,'weights':'distance','metric':'euclidean','algorithm':'brute','feature':'CoM, deskew, pixel:HOG .2:.8','official_aug':'same as Normal','handmade':'2560 original + 2560 augmented .44 + 640 original repeat + 640 disjoint augmented repeat'},
 'HGB_Normal':{'recipe':'N9','learning_rate':.1,'max_leaf_nodes':31,'l2_regularization':1.,'max_iter':300,'early_stopping':True,'validation_fraction':.1,'n_iter_no_change':10,'feature':'CoM + raw pixels + skimage HOG 324','official_aug':'30% size, stroke .28 replacement'},
 'HGB_Combined':{'recipe':'C6','learning_rate':.1,'max_leaf_nodes':31,'l2_regularization':1.,'max_iter':300,'early_stopping':True,'validation_fraction':.1,'n_iter_no_change':10,'feature':'CoM + raw pixels + skimage HOG 324','official_aug':'30% size, stroke .28 replacement','handmade':'2560 original CoM'},
 'ExtraTrees_Normal':{'recipe':'T02_feat18','n_estimators':100,'max_features':.18,'min_samples_leaf':1,'max_depth':None,'feature':'CoM + raw pixels + skimage HOG 324','official_aug':'30% size, stroke .28 replacement'},
 'ExtraTrees_Combined':{'recipe':'T02_feat18','n_estimators':100,'max_features':.18,'min_samples_leaf':1,'max_depth':None,'feature':'CoM + raw pixels + skimage HOG 324','official_aug':'30% size, stroke .28 replacement','handmade':'2560 original CoM'},},
 'training_time':'augmentation+training preprocessing+feature extraction+fit, excludes data loading, validation, model serialization',
 'inference_time':'batch 1, end-to-end feature extraction + predict, 16 warmup calls then 5 passes of 1280; milliseconds/image',
 'validation_count':1280,'class_counts':[80]*16,'precision_average':'macro','f1_average':'macro','validation_used_to_tune':False,'original_test_used':False,'professor_test_used':False,
 'version_note':'common sklearn 1.8.0; HGB reports final training with 1.9.1. Existing HGB exact numerical reproduction not assumed.'}
for name,n in COUNTS.items(): CONFIG['models'][name]['training_rows']=n

def digest(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write_json(p,d): Path(p).write_text(json.dumps(d,ensure_ascii=False,indent=2,default=str)+'\n',encoding='utf-8')
def environment():
 return {'python':platform.python_version(),'platform':platform.platform(),'cpu':next((s.split(':',1)[1].strip() for s in Path('/proc/cpuinfo').read_text().splitlines() if s.startswith('model name')),platform.processor()),'cpu_affinity':sorted(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else None,'threads':2,'versions':{p:importlib.metadata.version(p) for p in ('numpy','scipy','scikit-learn','scikit-image','joblib')},'threadpools':threadpool_info()}
def read_training():
    audit=json.loads((BASE/'development/source_audit.json').read_text()); assert audit['official_source_sha256']=='0e9570d0eb04c0c1da99d043b85bfdab7f3b639eebe4b10335b05b57ad671879'
    assert not audit['original_test_accessed'] and not audit['new_validation_accessed']
    with np.load(BASE/'development/official_development_only.npz',allow_pickle=False) as z: off={k:z[k] for k in z.files}
    with np.load(BASE/'development/handmade_training_only.npz',allow_pickle=False) as z: wr={w:{'X':z[f'X{w}'].astype(np.float32),'y':z[f'y{w}'].astype(np.int64),'sha256':audit['handmade_sources'][str(w)]} for w in W}
    off['sha256']=audit['official_source_sha256']; assert off['X_train'].shape==(76800,784) and off['X_val'].shape==(19200,784)
    assert all(wr[w]['X'].shape==(640,784) and np.array_equal(np.bincount(wr[w]['y'],minlength=16),np.full(16,40)) for w in W)
    return off,wr

def hybrid(raw):
    a=BatchedCoM().transform(np.asarray(raw,dtype=np.float32).reshape(-1,784)); b,_=deskew(a); del a
    h=hog_features(b); result=hybrid_features(b,h,pixel_weight=.2); return result

def feature(name,raw):
    raw=np.asarray(raw,dtype=np.float32).reshape(-1,784)
    if name.startswith('MLP'): return process(raw,'com',20)
    if name.startswith(('KNN','SVC')): return hybrid(raw)
    return et_extract(process(raw,'com',20),'pixels+hog')

def make_model(name):
    if name.startswith('MLP'):
        c=CONFIG['models'][name]
        return Pipeline([('scale_0_1',PixelScaler255()),('model',MLPClassifier(hidden_layer_sizes=tuple(c['hidden']),alpha=c['alpha'],batch_size=c['batch'],learning_rate_init=c['learning_rate'],random_state=SEED,activation='relu',solver='adam',early_stopping=False,max_iter=200,tol=.0001,n_iter_no_change=10))])
    if name.startswith('SVC'):
        svc,scaled,_=svc_baseline(); assert scaled and svc.kernel=='rbf'
        return clone(svc).set_params(C=1.,gamma='scale',cache_size=200)
    if name.startswith('KNN'): return fresh_knn().set_params(n_jobs=2)
    if name.startswith('HGB'): return HistGradientBoostingClassifier(learning_rate=.1,max_leaf_nodes=31,l2_regularization=1.,max_iter=300,early_stopping=True,validation_fraction=.1,n_iter_no_change=10,random_state=SEED)
    return ExtraTreesClassifier(n_estimators=100,max_features=.18,min_samples_leaf=1,max_depth=None,random_state=SEED,n_jobs=2)

def hand_aug(raw,indices,seed):
    resized,_=size_jitter(raw,indices,seed=seed); altered,_=knn_stroke(resized,strength=AUG_STRENGTH);return hybrid(altered)

def train_features(name,off,wr,train_cohorts=W):
    x=off['X_train'];y=off['y_train']; combo=name.endswith('Combined'); more={}
    if name=='MLP_Normal':
        Y=np.asarray(y,dtype=np.int32); out=process(x,'com',20); idx,t=nested_subset(Y,.8); half,_=balanced_indices(Y,seed=20261116); resized=scale_base(x,idx,t); changed,stats=mlp_stroke(resized,.14,idx,half); out[idx]=process(changed,'com',20); assert len(idx)==61440; return out,Y,{'augmented_rows':len(idx),**stats}
    if name.startswith(('MLP','HGB','ExtraTrees')):
        a,b,stats,_=prepareraw(off,wr,'scale30_stroke28')
        # prepareraw also centers all four historical cohorts. This unused work is
        # excluded from Normal timing by passing a lazy view below in benchmark; no validation data here.
        if name.startswith(('HGB','ExtraTrees')):
            a=et_extract(a,'pixels+hog')
            if combo: b={w:et_extract(b[w],'pixels+hog') for w in train_cohorts}
        if combo:
            a=np.concatenate([a]+[b[w] for w in train_cohorts]);y=np.concatenate([y]+[wr[w]['y'] for w in train_cohorts])
        return a,np.asarray(y,dtype=np.int32),stats
    if name.startswith('KNN'): a,y=assemble_training(x,y,BatchedCoM())
    else: a=hybrid(x)
    if not combo: return a,y,more
    raw=np.concatenate([wr[w]['X'] for w in train_cohorts]);ry=np.concatenate([wr[w]['y'] for w in train_cohorts]);wid=np.repeat(np.asarray(train_cohorts),640)
    offst=FULL_WRITER_OFFSET if len(train_cohorts)==4 else next(w for w in W if w not in train_cohorts)
    ix=balanced_nested_indices(wid,ry,seed=HAND_SEED+offst);allidx=ix[100]; orig=hybrid(raw); aug=hand_aug(raw,allidx,HAND_SEED+offst+100);ay=ry[allidx]
    if name.startswith('KNN'):
        q=ix[25]; r=np.setdiff1d(ix[50],ix[25],assume_unique=True); assert len(q)==len(r)==len(ry)//4
        assert np.array_equal(allidx,np.arange(len(ry)))
        a=np.concatenate([a,orig,aug,orig[q],aug[r]]); y=np.concatenate([y,ry,ay,ry[q],ay[r]])
        more={'handmade_original':len(ry),'handmade_augmented':len(ry),'handmade_original_repeat':len(q),'handmade_augmented_repeat':len(r)}
    else:
        rng=np.random.default_rng(TARGET_SEED+offst); target=[]
        for w in train_cohorts:
            for c in TARGET_CLASSES:
                pool=np.flatnonzero((wid==w)&(ry==c));assert len(pool)==40;target.append(rng.permutation(pool)[:20])
        target=np.sort(np.concatenate(target));assert len(target)==len(train_cohorts)*2*20
        tg=hand_aug(raw,target,TARGET_SEED+offst+1000);a=np.concatenate([a,orig,aug,tg]);y=np.concatenate([y,ry,ay,ry[target]])
        more={'handmade_original':len(ry),'handmade_augmented':len(ry),'handmade_targeted':len(target)}
    return a,y,more

# For HGB/ET Normal, the reference prepareraw's unused 4-writer centering is
# avoided via the exact original official-only implementation, using the same
# low-ratio subset and stroke functions. This is checked against prepareraw in smoke.
def official_only_30(off):
    from exp015_scale_stroke_grid import nested_subset as low_subset
    x,y=off['X_train'],off['y_train']; main=process(x,'com',20); idx,t=low_subset(y,.3);half,_=balanced_indices(y,seed=20261116)
    resized=scale_base(x,idx,t);changed,stats=mlp_stroke(resized,.28,idx,half);main[idx]=process(changed,'com',20)
    return main,{'n_aug':len(idx),**stats}

def train_one(name,out):
    target=out/name;target.mkdir(parents=True,exist_ok=False);off,wr=read_training();model=make_model(name)
    t=time.perf_counter()
    if name in ('HGB_Normal','ExtraTrees_Normal'):
        a,meta=official_only_30(off); a=et_extract(a,'pixels+hog');y=off['y_train']
    else:a,y,meta=train_features(name,off,wr)
    prep=time.perf_counter()-t
    assert a.shape==(COUNTS[name],784 if name.startswith('MLP') else 1108) and y.shape==(COUNTS[name],)
    print('FIT START',name,a.shape,flush=True);t=time.perf_counter()
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter('always'); model.fit(a,y)
    fit=time.perf_counter()-t; del a,y;gc.collect()
    # Serialization excluded from training timing.
    path=target/'model.joblib';probe=feature(name,off['X_train'][:16]);reference_probe=model.predict(probe);joblib.dump(model,path,compress=3);del model;gc.collect();m=joblib.load(path)
    assert np.array_equal(reference_probe,m.predict(probe));assert np.array_equal(m.classes_,np.arange(16))
    manifest={'model':name,'training_rows':COUNTS[name],'training_prepare_s':prep,'fit_s':fit,'training_time_s':prep+fit,'checkpoint_sha256':digest(path),'checkpoint_bytes':path.stat().st_size,'config':CONFIG['models'][name],'augmentation':meta,'environment':environment(),'warnings':[str(w.message) for w in seen],'validation_loaded_during_fit':False}
    # Official development score is a separate sanity check, NOT training time.
    pred=m.predict(feature(name,off['X_val']));manifest['official_dev_accuracy']=float(np.mean(pred==off['y_val']));manifest['official_dev_correct']=int(np.sum(pred==off['y_val']))
    # Only true matched reference case can be tested for exact repeat. Different
    # environment or four-cohort refit cannot be claimed bit-identical to CV.
    reference={'MLP_Normal':18551,'SVC_Normal':18983,'KNN_Normal':18851}
    if name in reference:manifest['reference_correct']=reference[name];manifest['reference_match']=manifest['official_dev_correct']==reference[name]
    write_json(target/'fit_manifest.json',manifest);print('FIT COMPLETE',name,manifest['training_time_s'],manifest['official_dev_accuracy'],flush=True)
    del m,off,wr;gc.collect()

def evaluate_one(name,out):
    target=out/name;man=json.loads((target/'fit_manifest.json').read_text());p=target/'model.joblib';assert digest(p)==man['checkpoint_sha256'];m=joblib.load(p)
    vpath=BASE/'handmade_validation_1280.npz';vmanifest=json.loads((BASE/'validation_manifest.json').read_text());assert digest(vpath)==vmanifest['merged_npz_sha256'];v=np.load(vpath,allow_pickle=False);X=v['X'].reshape(-1,784);y=v['y'];c=v['collector_id'];ix=v['sample_index'];assert len(y)==1280
    def one(row):return int(m.predict(feature(name,row[None,:]))[0])
    for row in X[:16]:one(row)
    timings=[];pred=None
    for _ in range(5):
        start=time.perf_counter();p=np.array([one(row) for row in X],dtype=np.int64);elapsed=time.perf_counter()-start;timings.append(elapsed*1000/len(X));assert pred is None or np.array_equal(p,pred);pred=p
    pp,rr,ff,ss=precision_recall_fscore_support(y,pred,labels=np.arange(16),zero_division=0)
    cm=confusion_matrix(y,pred,labels=np.arange(16));assert cm.sum()==1280
    result={'model':name,'training_rows':man['training_rows'],'training_time_s':man['training_time_s'],'training_prepare_s':man['training_prepare_s'],'fit_s':man['fit_s'],'inference_ms_per_image':float(np.mean(timings)),'inference_repeats_ms_per_image':timings,'accuracy':float(np.mean(pred==y)),'macro_precision':float(pp.mean()),'macro_f1':float(ff.mean()),'correct':int(np.trace(cm)),'validation_rows':len(y),'checkpoint_sha256':man['checkpoint_sha256'],'validation_sha256':digest(vpath),'collector_accuracy':{str(w):float(np.mean(pred[c==w]==y[c==w])) for w in W},'inference_environment':environment()}
    write_json(target/'validation_metrics.json',result)
    with (target/'predictions.csv').open('w',newline='') as f:
        z=csv.writer(f);z.writerow(['collector','index','true','pred']);z.writerows((int(a),int(b),LABELS[int(t)],LABELS[int(s)]) for a,b,t,s in zip(c,ix,y,pred))
    with (target/'per_class.csv').open('w',newline='') as f:
        z=csv.writer(f);z.writerow(['class','precision','recall','f1','support']);z.writerows(zip(LABELS,pp,rr,ff,ss))
    np.savetxt(target/'confusion_matrix.csv',cm,delimiter=',',fmt='%d',header=','.join(LABELS),comments='')
    print('VALIDATION COMPLETE',name,result['accuracy'],result['macro_precision'],result['macro_f1'],flush=True)
    return result

def smoke(out):
    assert sklearn.__version__=='1.8.0';off,wr=read_training();x=off['X_train'];y=off['y_train'];idx=np.concatenate([np.flatnonzero(y==j)[:24] for j in range(16)]);small=x[idx];ys=y[idx]
    test_deskew();test_hog()
    # Verify HGB and Extra Trees feature extraction is identical to HGB's run_all
    # pixel + projection + skimage HOG, after the projection columns are removed.
    a=process(small,'com',20);hgb=np.hstack([a,np.stack([hog(i,orientations=9,pixels_per_cell=(7,7),cells_per_block=(2,2)) for i in a.reshape(-1,28,28)]).astype(np.float32)])
    assert np.array_equal(hgb,et_extract(a,'pixels+hog'))
    rec=[]
    for name in MODELS:
        feat=feature(name,small);m=make_model(name)
        # Tiny-data smoke ONLY (not a performance result, never on new Validation).
        if name.startswith('MLP'):m.set_params(model__max_iter=2)
        if name.startswith('HGB'):m.set_params(max_iter=2,early_stopping=False)
        if name.startswith('ExtraTrees'):m.set_params(n_estimators=2)
        with warnings.catch_warnings():warnings.simplefilter('ignore');m.fit(feat,ys)
        p=m.predict(feat[:16]);assert len(p)==16 and np.array_equal(m.classes_,np.arange(16));rec.append({'model':name,'input_features':feat.shape[1],'smoke_predict_pass':True,'final_fit':False})
    write_json(out/'smoke.json',{'models':rec,'new_validation_accessed':False,'environment':environment()});print('SMOKE PASSED 10/10; NOT full-data fit',flush=True)

def summary(out):
    rows=[]
    for name in MODELS:
        p=out/name/'validation_metrics.json'
        if p.exists():rows.append(json.loads(p.read_text()))
    if rows:
        keys=['model','training_rows','training_time_s','training_prepare_s','fit_s','inference_ms_per_image','accuracy','macro_precision','macro_f1','correct','validation_rows']
        with (out/'summary.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore');w.writeheader();w.writerows(rows)
    return rows

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);ap.add_argument('--phase',choices=['smoke','fit','evaluate','all'],required=True);ap.add_argument('--models',nargs='+',choices=MODELS,default=MODELS);args=ap.parse_args();out=args.out;out.mkdir(parents=True,exist_ok=True)
    assert sklearn.__version__=='1.8.0'
    overlap=json.loads((BASE/'overlap_audit.json').read_text());assert overlap['training_exact_matches']==0 and sum(v['cosine_ge_0_995_pairs'] for v in overlap['sets'].values())==0
    conf=out/'FINAL_CONFIG.json'
    if conf.exists(): assert json.loads(conf.read_text())==CONFIG,'Configuration changed; use a new run'
    else:write_json(conf,CONFIG)
    with threadpool_limits(limits=2):
        if args.phase=='smoke':smoke(out);return
        if args.phase in ('fit','all'):
            for name in args.models:train_one(name,out)
        if args.phase in ('evaluate','all'):
            for name in args.models:evaluate_one(name,out);summary(out)
if __name__=='__main__':main()
