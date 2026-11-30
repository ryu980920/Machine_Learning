#!/usr/bin/env python3
"""Consolidate completed metrics and errors without inventing unexecuted results."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,csv,json,time,hashlib
from pathlib import Path
import numpy as np
from sklearn.metrics import confusion_matrix,precision_recall_fscore_support
P=argparse.ArgumentParser();P.add_argument('--private',type=Path,required=True);P.add_argument('--out',type=Path,required=True);a=P.parse_args();out=a.out;priv=a.private
labels=list('0123456789ABCDEF');vy=np.load(priv/'kit/handmade_validation_1280.npz',allow_pickle=False)['y'].astype(int)
# Preserve Pilot metrics in a separate directory even when the promoted full condition shares its name.
for line in (out/'logs/SVC_pilot.jsonl').read_text().splitlines():
 r=json.loads(line)
 if r.get('status')!='COMPLETE' or r.get('scope')!='NEW_STRATIFIED_PILOT_8528_BASE':continue
 d=out/'results'/'SVC_pilot_snapshot'/r['step']/r['condition'];d.mkdir(parents=True,exist_ok=True);(d/'metrics.json').write_text(json.dumps(r,indent=2)+'\n')
 # Prior pilot files may have been overwritten by the Full run. If the private
 # prediction still matches pilot aggregates, regenerate the confusion data.
 p=priv/f'SVC_{r["step"]}_{r["condition"]}_pred.npy'
 if not p.exists():continue
 z=np.load(p,allow_pickle=False);cm=confusion_matrix(vy,z,labels=np.arange(16));pr,rc,f1,sup=precision_recall_fscore_support(vy,z,labels=np.arange(16),zero_division=0)
 if int((z==vy).sum())!=r['correct'] or not np.allclose([pr.mean(),f1.mean()],[r['macro_precision'],r['macro_f1']],rtol=0,atol=1e-12):continue
 np.savetxt(d/'confusion_matrix.csv',cm,fmt='%d',delimiter=',',header=','.join(labels),comments='')
 with (d/'per_class.csv').open('w') as s:
  w=csv.writer(s);w.writerow(['class','precision','recall','f1','support']);w.writerows([[c,*row] for c,row in zip(labels,np.column_stack([pr,rc,f1,sup]))])
# Flatten all final aggregates; avoid duplicate pilot rows already in snapshot.
rows=[]
for p in sorted((out/'results').rglob('metrics.json')):
 r=json.loads(p.read_text())
 if 'correct' not in r or 'accuracy' not in r or 'dev_n' not in r:continue
 if 'SVC_pilot_snapshot' not in str(p) and r.get('family')=='SVC' and r.get('scope')=='NEW_STRATIFIED_PILOT_8528_BASE':continue
 r['file']=str(p.relative_to(out));rows.append(r)
fields=['family','step','condition','scope','training_rows','dims','correct','dev_n','accuracy','macro_precision','macro_recall','macro_f1','target_correct','corrected','regressed','protected_pass','target_pass','development_gate','official_correct','official_gate','official_status','accuracy_guardrails_pass','fit_s','original_native_fit_s','recovery_fit_s','batched_predict_s','file']
with (out/'results/summary_round2.csv').open('w') as s:
 w=csv.DictWriter(s,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)
expected={'STEP00':['baseline_official'],'STEP04':['targeted_aspect_100_per_class'],'STEP06':['geometry_weight0.05','geometry_weight0.1'],'STEP07':['PCA128'],'STEP09':['C2G2_TW2','C2G2_SW1.5','C2G2_SW1.5_TW2']}
lines=['# SVC/KNN 2차 Fine Tuning — 실제 실행 현황','',f'UTC snapshot: {time.strftime("%Y-%m-%d %H:%M:%S",time.gmtime())}. Seed 42, development 1280장, independent Test 미사용. 기존 최종 모델 선정 변경 없음.','', '## Full Training 및 공식 Validation','', '| Step | 조건 | 정답 | Accuracy | Precision | F1 | 개발 gate | 공식 정답 | 상태 |','|---|---|---:|---:|---:|---:|---|---:|---|']
for step,conds in expected.items():
 for cond in conds:
  if cond=='baseline_official':
   p=out/'results/SVC'/step/cond/'official_metrics.json';r=json.loads(p.read_text()) if p.exists() else {};lines.append(f'| {step} | {cond} | — | — | — | — | — | {r.get("correct","—")} | {"공식 평가 완료" if r else "미완료"} |');continue
  found=[r for r in rows if r.get('family')=='SVC' and r.get('scope')=='FULL_DEV' and r.get('step')==step and r.get('condition')==cond]
  if not found:lines.append(f'| {step} | {cond} | — | — | — | — | — | — | Full 미완료 |');continue
  r=found[-1];lines.append(f'| {step} | {cond} | {r["correct"]} | {100*r["accuracy"]:.4f}% | {100*r["macro_precision"]:.4f}% | {100*r["macro_f1"]:.4f}% | {r.get("development_gate")} | {r.get("official_correct","—")} | {r.get("official_status","—")} |')
lines+=['','## Pilot (8,528행 기준; Full 결과와 직접 비교 금지)','', '| Step | 조건 | 정답 | 개발 gate |','|---|---|---:|---|']
for r in rows:
 if r.get('family')=='SVC' and r.get('scope')=='NEW_STRATIFIED_PILOT_8528_BASE':lines.append(f'| {r["step"]} | {r["condition"]} | {r["correct"]} | {r.get("development_gate","기준")} |')
lines+=['','## KNN matched batch1','']
p=out/'logs/KNN_matched_timing.jsonl'
if p.exists():
 rr=[json.loads(s) for s in p.read_text().splitlines()];last=next((r for r in reversed(rr) if r['status'] in ['STOPPED','COMPLETE','PASS_COMPLETE','PROGRESS']),None)
 if last:lines+=['```json',json.dumps(last,ensure_ascii=False,indent=2),'```','Native sklearn end-to-end 측정. 완료된 block만 사용. 1280×5 완주 전에는 formal completion이 아님. 동시 SVC workload 및 CPU affinity 기록 참조.']
lines+=['','## 누락/오류 처리','- 기존 logger의 중복 키 오류로 최초 C2G2_TW2 및 SW1.5 개발 지표는 저장됐으나 체크포인트가 유실됨. 원본 오류 및 재실행 기록 보존.','- pairwise recovery는 별도 구현이며 원본 native 학습시간과 합치지 않는다. 재구성 모델은 기존 개발 예측 전체 일치 검증 및 official vector/native cross-check를 수행한 경우만 확인 완료로 기록.','- 신규 우수 조건 조합은 단독 Full/official gate 통과 후에만 수행 가능. 해당 행이 없는 조합은 미실행.','- 미완료 수치를 추정하지 않으며 원본/교수님 Test 미사용.']
(out/'ROUND2_REPORT.md').write_text('\n'.join(lines)+'\n')
# Update the per-Step logs in separate Round2 step directory, preserving historical logs.
for step in sorted({r.get('step') for r in rows if r.get('family')=='SVC' and r.get('step')}):
 d=out/'logs/round2_steps';d.mkdir(exist_ok=True);ss=[f'# EXP-FT2-SVC-{step[4:]} — 연속 실측 로그','', '| 조건 | 범위 | 학습행 | 정답 | Acc % | P % | F1 % | BDC | Gate | 공식 | 상태 |','|---|---|---:|---:|---:|---:|---:|---:|---|---:|---|']
 for r in rows:
  if r.get('family')=='SVC' and r.get('step')==step:ss.append(f'| {r["condition"]} | {r["scope"]} | {r.get("training_rows","—")} | {r["correct"]} | {100*r["accuracy"]:.4f} | {100*r["macro_precision"]:.4f} | {100*r["macro_f1"]:.4f} | {r.get("target_correct","—")} | {r.get("development_gate","기준")} | {r.get("official_correct","—")} | {r.get("official_status","—")} |')
 ss+=['','실행 시각·조건·오류 및 재현 코드: logs/*.jsonl, code/*.py. 미완료는 ROUND2_REPORT.md 참조.'];(d/f'SVC_{step}.md').write_text('\n'.join(ss)+'\n')
print(f'{len(rows)} actual dev rows in summary; {len(lines)} report lines')
