from approved_inference import ApprovedPredictor,digest
import argparse,sys,json,time
from pathlib import Path
import numpy as np
from sklearn.metrics import confusion_matrix,precision_recall_fscore_support
from threadpoolctl import threadpool_limits
p=argparse.ArgumentParser();p.add_argument('--kit',type=Path,required=True);p.add_argument('--models',type=Path,required=True);p.add_argument('--reference',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
sys.path.insert(0,str(a.kit));import final_benchmark as fb
npz=a.kit/'handmade_validation_1280.npz';assert digest(npz)=='73de49ac0a0e05eba5099a0a8c31b332ac8abec3fd7eebbc69eb875210770f31'
with np.load(npz,allow_pickle=False) as z:raw=z['X'].reshape(-1,784);y=z['y']
assert len(y)==1280
results={}
for family in ('KNN_Combined','SVC_Combined'):
 t=time.perf_counter();predictor=ApprovedPredictor(family,a.models/(family+'.joblib'),fb);pred=predictor.predict(raw);cm=confusion_matrix(y,pred,labels=np.arange(16));p,r,f,_=precision_recall_fscore_support(y,pred,labels=np.arange(16),zero_division=0)
 ref=a.reference/(family+'_confusion_matrix.csv');old=np.loadtxt(ref,delimiter=',',skiprows=1,dtype=int);assert old.shape==(16,16);assert np.array_equal(cm,old),(family,cm-old)
 results[family]={'checkpoint_sha256':digest(a.models/(family+'.joblib')),'development_n':len(y),'correct':int((pred==y).sum()),'accuracy':float((pred==y).mean()),'macro_precision':float(p.mean()),'macro_recall':float(r.mean()),'macro_f1':float(f.mean()),'confusion_matrix_exact_match':True,'runtime_s_including_model_load':time.perf_counter()-t,'scope':'new serialized package inference; prior development set, not independent test'}
 print(family,results[family],flush=True);a.out.write_text(json.dumps(results,indent=2)+'\n')
