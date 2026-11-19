# Degradation profiling: workflow and analysis reminder

This pilot asks how Gaussian blur changes image-derived profiles of the **same
reference objects**. It compares MorphEm context-crop embeddings and
CellProfiler-style (CP) object measurements. The exploratory notebooks were
retired; this is a brief record of their analysis design, not an executable
replacement. Refactoring analysis orchestration into scripts/CLIs is future work.

## Current entry points

- [MorphEm launcher](profile_blur_pilot.sh): five fluorescence channels,
  nucleus-centered 128 × 128 context crops, one 384-dimensional embedding per
  channel. These are unmasked context crops, not isolated single cells.
- [CP launcher](profile_blur_cp.sh): full-FOV measurements of selected reference
  nuclei and unique best-matched whole cells, using unchanged segmentation masks.
  The launcher caps selection at 50 eligible nuclei per cell line × density ×
  acquisition plate × well × site before measurement; this is separate from the
  later analysis sampling below.
- [End-to-end pilot instructions](../1.image_degradation_simulation/README.md#full-fov-blur-profiling-pilot):
  ingestion prerequisites, degradation generation, config overrides and dry runs.

Both launchers use [project_config.yaml](../project_config.yaml) through
[WorkflowPaths](../utils/pedcp_workflow.py). Completed collection catalogs provide
metadata; source image/outline mounts are not required. Current pilot channels
are `IllumAGP`, `IllumDNA`, `IllumER`, `IllumMito`, and `IllumRNA`. Correction has
already been applied by ingestion; do not correct again. Historical outputs with
`Orig*` names must not be relabeled as new corrected results.

Default comparisons are reference plus low/mid/high Gaussian blur, with
σ = 0.8√10, 0.8√30 and 0.8√60 pixels. Masks, coordinates and object attribution
remain fixed. Each observation must retain its matching reference identity across
all sources; changing the reference requires fresh downstream outputs.

## What the retired notebooks did

### 2.1 — Joint MorphEm landscape

1. Validate completed profiles, source fingerprints, metadata and channel/crop
   pairing. Consider all FOVs by default.
2. Uniformly sample up to **200 eligible reference anchors per cell line ×
   seeding density × plate**, seed 42. Keep rare strata and preserve the exact
   sampled identities in every source. Save coverage and selection identities.
3. Concatenate five independent 384-dimensional channel blocks into a
   1,920-dimensional profile. Do not average channels or add feature scaling,
   whitening or L2 normalization.
4. Fit one exact mean-centered PCA retaining ≥95% variance, jointly over the
   sampled reference and blur profiles, then one shared full UMAP. Pilot UMAP
   settings were 30 neighbors and minimum distance 0.15; seed 42.
5. Export condition-colored maps, PCA spectrum, matched trajectories, reference
   L2/relative L2/cosine drift, ECDFs, dose curves and FOV/well-balanced summaries.

Surviving orchestration primitives: `inspect_run()`, `assemble_profiles()`,
`fit_pca95()`, `embed_umap()` and `distances()` in
[embedding.py](../utils/profiling/embedding.py).

### 2.2 — Independent MorphEm channel landscapes

Reuse the exact sampled cohort and row pairing from 2.1. Split the concatenated
matrix into its original channel blocks and fit a separate PCA95/full UMAP per
channel. Recompute channel-specific reference and successive-blur distances;
never reuse joint-profile distances as channel distances. Use the same
illustrative crop identities across channels. Export channel maps, trajectories,
per-line atlases, dose curves and cross-channel drift summaries.

### 2.3 — CP missingness audit and compartment landscapes

1. Audit **every raw measurement shard** before analysis sampling. Distinguish
   geometry, single-channel and channel-pair scopes: structural NaN padding
   outside a row's scope is not missing measurement data. Retain warning logs
   and count NaN/infinity separately.
2. Independently sample up to **200 already-profiled objects per cell line ×
   density × plate per compartment**, seed 42. Deduplicate cells shared by
   selected nuclei and pair every selected object across sources. Nuclear and
   cell cohorts are not interchangeable, nor necessarily matched to MorphEm.
3. Exclude fixed-mask geometry from the primary blur-sensitive embedding.
   Fit feature filtering on references only: drop features with >20% reference
   nonfinite values or zero reference variance.
4. If an object's profile has >30% nonfinite values among initially retained
   features in **any source**, exclude its whole matched group. Recheck reference
   variance after paired QC. Save all feature and pair-exclusion decisions.
5. Fit median imputation and feature-wise mean/std scaling on surviving
   **references only**, then apply unchanged to variants. Do not clip or add
   missingness indicators. Fit joint PCA95/full UMAP separately per compartment.
6. Export full-data audits, sampling/retention reports, preprocessing models,
   cleaned matrices, embedding/drift tables and compartment-specific figures.

Surviving helpers: `prepare_cp()` and `clean_cp_compartment()` in
[cp_embedding.py](../utils/profiling/cp_embedding.py), followed by the shared
PCA/UMAP helpers and `render_cp_reports()` in
[cp_embedding_plots.py](../utils/profiling/cp_embedding_plots.py).

### 2.4 — Independent CP channel landscapes

Start from the completed 2.3 analysis, not the raw profiling run. Preserve its
exact kept rows, feature decisions and reference-fitted medians/scales. Select
only retained single-channel features attributed to each channel; exclude
geometry and channel-pair measurements. Fit independent PCA95/full UMAP spaces
per channel/compartment and recompute channel-specific missingness and drift.
Reuse parent illustrative object identities across channels within a compartment.

`fit_cp_channels()` and `render_cp_channels()` survive in
[cp_channel_embedding.py](../utils/profiling/cp_channel_embedding.py).
Their provenance/hash checks protect completed-parent and output reuse.

### 2.5 — Exploratory single-cell kNN pilot

Consumed the completed per-channel CP analyses from 2.4 for exploratory
single-cell nearest-neighbor analysis, with a separate timestamped output
directory. This was downstream analysis, not another profiling or segmentation
step. Its notebook-local kNN orchestration is not retained as a supported helper;
the exact neighbor metric, exclusions and evaluation protocol must be specified
and tested explicitly during the future refactor rather than inferred from the
PCA/UMAP settings above.

## Interpretation and future refactor

- UMAP is qualitative. Coordinates, orientations, areas and path lengths are
  not comparable between independently fitted channels or compartments.
- Quantitative drift uses original MorphEm or reference-standardized CP space,
  not UMAP distances. Zero-norm relative/cosine distances remain undefined.
- CP imputation may attenuate drift; paired QC depending on variants may select
  easier objects. Always read missingness/retention reports alongside drift.
- Warning emissions are not affected-object counts. Objects/crops are nested
  within FOVs/wells; IQR bands are descriptive, not confidence intervals.
- Balancing changes the target population. Fixed-mask geometry is not expected
  to drift, and low profile drift does not prove preserved phenotype.
- Preserve raw profiles, reference identities, exact channel order, sampling
  coverage, preprocessing decisions and configuration hashes. Obtain cohort and
  feature counts from artifacts, not historical pilot counts. Use fresh outputs
  when settings change; never silently adopt partial or incompatible analyses.

`WorkflowPaths` reserves consistent analysis locations, but no end-to-end
analysis CLI is supplied yet. Earlier notebooks' plotting/report glue and the
single-cell pilot require deliberate reconstruction, not just path replacement.

## Tests

Current full-FOV suites live in [tests/degradation](../tests/degradation/) and
[tests/profiling](../tests/profiling/), separate from the older crop-stack tests
still at the test root. Run them with `python -m pytest tests/degradation/
tests/profiling/` in the project environment. Profiling includes config-driven
workflow, CP, MorphEm, warning-log and embedding regressions; real MorphEm tests
require an explicitly configured cached checkpoint.
