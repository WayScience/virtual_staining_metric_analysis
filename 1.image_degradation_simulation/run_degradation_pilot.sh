#!/usr/bin/env bash
# Run in the existing project environment; extra arguments override defaults.
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${PYTHONPATH:+${PYTHONPATH}:}${REPO_ROOT}"

# Defaults include every intensity channel, including brightfield.
# Append --channels <names...> to restrict channels, or --dry-run to plan only.
overrides=()
if [[ -n "${REFERENCE_ROOT:-}" ]]; then overrides+=(--reference "$REFERENCE_ROOT"); fi
if [[ -n "${OUTPUT_ROOT:-}" ]]; then overrides+=(--output-root "$OUTPUT_ROOT"); fi
exec "${PYTHON:-python}" -u -m utils.degradation \
  "${overrides[@]}" \
  --sample-seed "${SAMPLE_SEED:-42}" \
  --workers "${WORKERS:-2}" \
  "$@"
