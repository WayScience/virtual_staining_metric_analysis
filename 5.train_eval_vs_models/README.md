# Train virtual staining models

## 5.1 Export U2-OS tiles

After ingesting the five training collections, export all 25 aligned 256 × 256 tiles per FOV.
Each density holds out one whole plate–well pair for validation (seed 42).

```bash
bash 5.train_eval_vs_models/5.1.export_train.sh
```

Outputs go to `<large_output_root>/pedcp90-train/<density>/` by default.
Each directory contains `data/train-*.parquet`, `data/validation-*.parquet`, `export.json`, and `_SUCCESS`.
