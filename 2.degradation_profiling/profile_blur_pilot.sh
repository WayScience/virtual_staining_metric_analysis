#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${PYTHONPATH:+${PYTHONPATH}:}${REPO_ROOT}"

# Use the active project environment; append --dry-run to validate without inference.
exec "${PYTHON:-python}" -u -m utils.profiling morphem \
  --channels IllumAGP IllumDNA IllumER IllumMito IllumRNA \
  --crop-size 128 \
  --batch-size 128 \
  --device cuda \
  "$@"
