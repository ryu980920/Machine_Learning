import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='2'
from pathlib import Path
import hashlib, json, shutil, time, argparse
import numpy as np, joblib
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier
from threadpoolctl import threadpool_limits
def digest(p):
 with p.open('rb') as fp:return hashlib.file_digest(fp,'sha256').hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('--knn-source',type=Path,required=True);p.add_argument('--svc-source',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();R=a.out;M=R/'models';M.mkdir(parents=True,exist_ok=True)
 with threadpool_limits(2):
  assert digest(a.svc_source)=='c0840adebd8a28c33b542f3f55f20619dbf62fbe29422f8d3e26107cc9e34727'
  assert digest(a.knn_source)=='ff046fffafc27cf19bb0a3e6a997b55c2af42b9494c556d6851c3ea06a5df6d9'
  shutil.copyfile(a.svc_source,M/'SVC_Combined.joblib')
  t=time.perf_counter();old=joblib.load(a.knn_source);x=old._fit_X;y=old.classes_[old._y];assert x.shape==(113920,1108)
  pc=PCA(n_components=512,svd_solver='covariance_eigh').fit(x);xt=np.ascontiguousarray(pc.transform(x)[:,:160]);del old,x
  knn=KNeighborsClassifier(n_neighbors=3,weights='distance',metric='euclidean',algorithm='brute',n_jobs=2).fit(xt,y)
  joblib.dump({'model':knn,'pca':pc,'params':{'pca_retained':160,'threshold':.65,'adaptive_k':7,'target_classes':[11,12,13],'backend':'BLAS_screen_exact_refine'}},M/'KNN_Combined.joblib',compress=3)
  (R/'package_build.json').write_text(json.dumps({'source_checkpoint_sha256':digest(a.knn_source),'KNN_Combined':{'sha256':digest(M/'KNN_Combined.joblib'),'bytes':(M/'KNN_Combined.joblib').stat().st_size,'packaging_s':time.perf_counter()-t},'SVC_Combined':{'sha256':digest(M/'SVC_Combined.joblib'),'bytes':(M/'SVC_Combined.joblib').stat().st_size},'private_evaluation_images_included':False,'original_test_used':False,'professor_test_used':False},indent=2)+'\n');print((R/'package_build.json').read_text(),flush=True)
if __name__=='__main__':main()
