# models/

- `common.py` — shared config loading, feature-column selection, and the
  **host-level train/val/test split**: features come from overlapping 20s
  sliding windows at 1s stride, so a random row split would leak near-duplicate
  windows across train/test. Splitting whole hosts avoids that and evaluates
  genuine generalization to unseen co-location contexts.
- `train_xgboost.py` — trains the gradient-boosted-trees classifier (engine
  picked by `model.type` in config: `lightgbm` or `xgboost`; filename retained
  for the established module layout). One joint model over both containers'
  CPU+memory features — this is the first working model in the pipeline.
  Tunes its decision threshold on the validation split (not test) to correct
  for class imbalance, since the confirmed-event positive rate is ~2%.
- `train_lstm.py` — not yet built (sequence model, deferred — needs PyTorch;
  see `features.md`).

## Run standalone

```bash
python -m models.train_xgboost --config config/config.yaml
```

Outputs a `.joblib` bundle (`data/models/`) with the fitted model, feature
column order, and tuned threshold, plus a results JSON (`data/eval/`) with
classification metrics and lead-time-before-degradation.
