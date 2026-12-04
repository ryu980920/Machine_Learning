# EXP_TRAIN_TIME_001 — 2026-12-04

SVC Combined Round2 independent training-time reproduction; **incomplete_timeout**. Separate from [final Test](../EXP_TEST_002/README.md). Original training artifact returned HTTP 404; public official and team data hashes and professor Round1 hash verified. Original split and augmentation routines used, 90,782 training rows, 1,114 dimensions. Time limit 200 s terminated feature extraction after 7,680 rows had been written (8.46%). No full training-time result; historical Fit 340.180258894 s remains separate. Test2 not read. Original checkpoint hash unchanged.

| Stage | Measured seconds | Status |
|---|---:|---|
| Source reconstruction | 22.194231710000054 | completed |
| Augmentation | 1.1811918000000787 | completed |
| Professor split / overlap audit | 4.8539207129999795 | completed |
| Full feature extraction | — | timeout |
| New fit | — | not reached |
| New total training | — | not measured |
| Historical fit | 340.180258894 | existing measurement only |

Completed full repetitions: 0. Do not extrapolate or add historical fit to partial times as a measured total. Partial private feature cache removed after audit.

[Summary CSV](summary.csv) · [Result JSON](result.json) · [Events](events.jsonl) · [Console](console_prepare.log).

Public log values are transcribed from the original EXP_TRAIN_TIME_001 attempt files; JSON event whitespace is normalized. Original reproduction script (measure.py), raw attempt ZIP and private inputs remain in the team-only package. No model replacement, Test2 access, or new performance evaluation in this attempt.
