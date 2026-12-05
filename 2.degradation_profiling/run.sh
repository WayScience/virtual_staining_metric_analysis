#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

# Python owns selection, the shared capped cohort, sequential backends and resume.
# No cd: caller-relative --config and explicit path overrides retain their meaning.
exec "${PYTHON:-python}" -u -m utils.profiling run \
  --channels IllumAGP IllumDNA IllumER IllumMito IllumRNA \
  "$@"
