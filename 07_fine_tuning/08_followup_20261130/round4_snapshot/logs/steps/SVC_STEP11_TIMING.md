# SVC STEP11: formal paired end-to-end timing

C2_G2 retrained reference (same development and official correct counts; not the approved binary) versus geometry005_SW15. Same 1280 development images, 5 repeats, 32-image atomic blocks, 16 warmup images, rotated candidate order, threads2, no simultaneous local training/evaluation job. Each timed invocation independently extracts image features and calls native sklearn predict.

- Baseline: 23.32412551703125 ms/image
- Candidate: 24.081273486875 ms/image
- Increase: 3.24620088882166%, within 10% preferred threshold
- 6400 timed calls per model, 200 blocks, prediction mismatches 0/6400 for both.

Raw block totals, environment and full logs are in results/SVC_timing_geometry005_SW15 and logs/svc_native_timing.jsonl. The approved model remains unchanged pending leader approval.
