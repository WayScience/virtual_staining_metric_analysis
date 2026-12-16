# Object-attributed degradation IQA

Compare the completed PedCP90 reference collection with the **same six Gaussian blur datasets used by profiling**, using the saved profiling sampling plan.

## Run

```bash
bash 3.degradation_metric_eval/run.sh --dry-run
bash 3.degradation_metric_eval/run.sh
```

- Reference: `<large_output_root>/pedcp90/reference`.
- Degradations: `<large_output_root>/pedcp90/degradation/full/gaussian_blur/`.
- Frozen cohort: `<large_output_root>/pedcp90/profiling/production/`.
- IQA output: `<large_output_root>/pedcp90/iqa_metrics/production/`.
- Device: `cuda`, with FP32 and TF32 disabled, as in MorphEm. Explicitly use
  `--device cpu` if CUDA is unavailable; there is no silent CPU fallback.
- Workers: `pedcp.workers` (currently 16); threads per worker: 1.
- Channels: IllumAGP, IllumDNA, IllumER, IllumMito, IllumRNA.
- Metrics: SSIM, PSNR, MAE, LPIPS, DISTS, foreground SSIM and foreground PSNR.

Override with `--config`, `--reference`, `--degradation-root`, `--profiling-root`,
`--output-root`, `--channels`, `--metrics`, `--device`, `--workers`,
`--threads-per-worker`, or `--batch-size` (36 object/channel pairs by default,
matching the existing metric specification).
`--variants` accepts explicit
completed collections; `--degradations` accepts production families.
Selected
sources/channels must belong to the frozen profiling cohort.
A missing or changed
cohort is an error, **never a trigger to resample**.
`--limit-fovs` takes a
deterministic subset of that cohort; it does not choose new objects.

## What a score means

Each score uses **exactly the saved 128×128 nucleus-centered crop** and the same `object_id` (nucleus), `matched_cell_id`, FOV, and coordinates as MorphEm featurized patches and also the cp measure featurized single objects.
The crop includes background and potentially neighboring cells, just as MorphEm does
