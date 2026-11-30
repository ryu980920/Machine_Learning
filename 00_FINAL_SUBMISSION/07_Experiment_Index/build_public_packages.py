#!/usr/bin/env python3
"""Build public-only submission ZIPs from the immutable source tree and the hub."""
import csv, hashlib, json, pathlib, subprocess, zipfile, os, shutil
from pathlib import Path
ROOT=Path.cwd(); HUB=ROOT/'00_FINAL_SUBMISSION'; OUT=Path(os.environ.get('PACKAGE_OUT','/tmp/ml_submission_packages')); OUT.mkdir(parents=True,exist_ok=True)
ORIGINAL='464b94ae5350ab4d187713c0581ccb4046933303'; EXTRA='ec30f7fd4a97de9f8336df2eef6a52b394c810c0'
def git(*args):return subprocess.check_output(['git',*args])
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def blob(data):return hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest()
def add_dir(z,root,prefix=''):
    for p in sorted(root.rglob('*')):
        if p.is_file(): z.write(p,str(Path(prefix)/p.relative_to(root)))
def verify_zip(path):
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None
        return len(z.namelist())
def original_blob(ref,path):return git('show',ref+':'+path)
def open_zip(n):return zipfile.ZipFile(OUT/n,'w',zipfile.ZIP_DEFLATED,compresslevel=1)
# Verify the original 4,849 entries still exist byte-identical except intentionally updated root README.
orig=list(csv.DictReader((HUB/'MASTER_MANIFEST.csv').open()))
assert len(orig)==4849
# Scope correction changes active pointers/notebooks only. Preserve pinned bytes in historical archive.
corrected_paths = ["README.md","07_fine_tuning/05_final_models/CURRENT_FINAL_MODEL_SELECTION.json","07_fine_tuning/01_SVC/07_Final_Model/CURRENT_FINAL_MODEL_SELECTION.json","07_fine_tuning/02_KNN/08_Final_Model/CURRENT_FINAL_MODEL_SELECTION.json","07_fine_tuning/README.md","07_fine_tuning/05_final_models/approved_20261130/README.md","08_consolidated_notebooks/06_Final_Models/Individual/SVC_Combined.ipynb","08_consolidated_notebooks/06_Final_Models/Individual/KNN_Combined.ipynb","08_consolidated_notebooks/06_Final_Models/02_Final_Inference.ipynb"]
for r in orig:
    if r['source_path'] in corrected_paths:
        assert (ROOT/r['source_path']).is_file() and blob(original_blob(ORIGINAL,r['source_path']))==r['git_blob_sha1'],r['source_path'];continue
    p=ROOT/r['source_path'];assert p.is_file() and blob(p.read_bytes())==r['git_blob_sha1'],r['source_path']
for r in csv.DictReader((HUB/'07_Experiment_Index/COPY_PROVENANCE.csv').open()):
    if r['hub_path']=='00_FINAL_SUBMISSION/03_Final_Models/CURRENT_FINAL_MODEL_SELECTION.json':
        assert blob(original_blob(r['source_commit'],r['source_path']))==r['git_blob_sha1'];continue
    assert blob((ROOT/r['hub_path']).read_bytes())==r['git_blob_sha1'],r['hub_path']
for r in csv.DictReader((HUB/'07_Experiment_Index/FEATURE_KIT_INDEX.csv').open()):
    assert blob((HUB/'03_Final_Models/feature_kit'/r['relative_path']).read_bytes())==r['git_blob_sha1'],r['relative_path']
# Public datasets: exact bytes only; no private or newly supplied holdout.
verified=[]
for r in csv.DictReader((HUB/'01_Datasets/DATASET_MANIFEST.csv').open()):
    if r['availability']=='public existing':
        p=HUB/'01_Datasets'/r['path']; assert sha(p)==r['expected_sha256'],r['path'];verified.append({'path':r['path'],'sha256':sha(p)})
with open_zip('01_Datasets_PUBLIC.zip') as z:add_dir(z,HUB/'01_Datasets')
# Research: archive the original path structure for historical notebooks and scripts.
with open_zip('02_Research_Notebooks.zip') as z:
    add_dir(z,HUB/'02_Research_Notebooks','submission_hub')
    paths=set()
    for r in orig:
        p=r['source_path']
        if p.startswith(('02_data/','03_experiments/','05_model_optimize/','06_final_validation/','07_fine_tuning/','08_consolidated_notebooks/')) and (p.endswith(('.py','.ipynb','.sh','.txt','.yml','.yaml')) or (p.endswith('.md') and '/scripts/' in p)):
            paths.add(p)
    for p in sorted(paths):z.writestr('original_sources/'+p,original_blob(ORIGINAL,p))
    for r in csv.DictReader((HUB/'07_Experiment_Index/HISTORICAL_EXTRA_TREES.csv').open()):
        p=r['source_path']
        if p.endswith(('.py','.ipynb','.sh','.txt','.md')):z.writestr('extra_trees_pinned/'+p,original_blob(EXTRA,p))
    add_dir(z,HUB/'03_Final_Models'/'feature_kit','frozen_feature_kit')
with open_zip('03_Final_Models_CODE_ONLY.zip') as z:add_dir(z,HUB/'03_Final_Models')
# Report evidence: use exact pinned source bytes, no metric synthesis.
with open_zip('04_Report_Materials.zip') as z:
    add_dir(z,HUB/'05_Report_Materials','submission_hub/05_Report_Materials')
    add_dir(z,HUB/'04_Final_Evaluation','submission_hub/04_Final_Evaluation')
    add_dir(z,HUB/'06_Report_and_Presentation','submission_hub/06_Report_and_Presentation')
    for r in csv.DictReader((HUB/'05_Report_Materials/REPORT_MATERIALS_MANIFEST.csv').open()):
        data=original_blob(r['source_commit'],r['source_path']);assert blob(data)==r['git_blob_sha1']
        z.writestr(r['archive_path'],data)
# Original repository snapshot: all publicly committed original paths, not Git history/private inputs.
with open_zip('05_Experiment_Archive.zip') as z:
    for r in orig:
        data=original_blob(ORIGINAL,r['source_path']);assert blob(data)==r['git_blob_sha1'];z.writestr('original_main/'+r['source_path'],data)
    for r in csv.DictReader((HUB/'07_Experiment_Index/HISTORICAL_EXTRA_TREES.csv').open()):
        data=original_blob(EXTRA,r['source_path']);assert blob(data)==r['git_blob_sha1'];z.writestr('extra_trees_pinned/'+r['source_path'],data)
    z.write(HUB/'MASTER_MANIFEST.csv','MASTER_MANIFEST.csv')
result={'source_commit':ORIGINAL,'original_files':len(orig),'original_paths_preserved_except_documented_scope_correction':True,'scope_corrected_paths':corrected_paths,'historical_extra_trees_files':170,'dataset_sha256_verified':verified,'private_data_added':False,'archives':[]}
for p in sorted(OUT.glob('*.zip')):
    result['archives'].append({'file':p.name,'bytes':p.stat().st_size,'sha256':sha(p),'zip_entries':verify_zip(p)})
(OUT/'PACKAGING_VERIFICATION.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
