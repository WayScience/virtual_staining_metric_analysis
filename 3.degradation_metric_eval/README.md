# Object-attributed degradation IQA

Compare the PedCP90 reference with **all 36 production variants** (six families × six magnitudes) using the saved profiling sampling plan.

## Run

```bash
bash 3.degradation_metric_eval/run.sh --dry-run
bash 3.degradation_metric_eval/run.sh
```

- Reference: `<large_output_root>/pedcp90/reference`.
- Degradations: `<large_output_root>/pedcp90/degradation/full/`.
- IQA output: `<large_output_root>/pedcp90/iqa_metrics/production_all/`.
- Device: `cuda` (FP32, TF32 disabled); CPU requires `--device cpu`.
- Workers: `pedcp.workers` (currently 16); threads per worker: 1.
- Channels: IllumAGP, IllumDNA, IllumER, IllumMito, IllumRNA.
- Metrics: SSIM, PSNR, MAE, LPIPS, DISTS, foreground SSIM, foreground PSNR and spectral PCC.

Override with `--config`, `--reference`, `--degradation-root`, `--profiling-root`,
`--output-root`, `--channels`, `--metrics`, `--device`, `--workers`,
`--threads-per-worker`, or `--batch-size` (36 object/channel pairs by default,
matching the existing metric specification).

## What a score means

Each score uses **exactly the saved 128×128 nucleus-centered crop** and the same `object_id` (nucleus), `matched_cell_id`, FOV, and coordinates as MorphEm featurized patches and also the cp measure featurized single objects.
The crop includes background and potentially neighboring cells, just as MorphEm does
