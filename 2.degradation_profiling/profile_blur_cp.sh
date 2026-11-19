#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${PYTHONPATH:+${PYTHONPATH}:}${REPO_ROOT}"

# Match the existing MorphEm blur cohort without additional instance sampling.
# CP uses CPUs, original masks, and all default families for nuclei and cells.
# Append --dry-run to validate; repeat the same command to resume completed shards.
exec "${PYTHON:-python}" -u -m utils.profiling cp \
  --channels IllumAGP IllumDNA IllumER IllumMito IllumRNA \
  --crop-size 128 \
  --batch-size 128 \
  --max-instances-per-stratum 50 \
  --strata cell_line seeding_density Metadata_Plate Metadata_Well Metadata_Site \
  --instance-seed 42 \
  --workers 16 \
  --threads-per-worker 1 \
  "$@"
