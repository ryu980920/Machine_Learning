# Execution interruptions
- KNN official initial attempt stopped at feature generation due to container timeout. Retry completed all five original-baseline-gated conditions; first and retry logs retained.
- SVC triple initial private evaluation stopped after native dev metrics were written due to container timeout. Checkpoint remained intact; the queued retry completed dev and official verification and retained both events.
- Native timing intentionally ended after 3 complete 32-image blocks. It is partial, not a completed 1280 × 5 evaluation. All four model predictions matched batch references for all measured images.
- GitHub Actions run 46332316382 completed success, 4/4 full fits; separate private dev and gated official evaluation completed. Combination run 46333466076 was in progress at snapshot; no combination performance claimed.
- No local worker intentionally left running. Original Test / professor Test not used; no automatic model replacement.
