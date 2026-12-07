"""Coordinate both backends on a single reference sampling plan."""

from __future__ import annotations

import fcntl
import json
import os
from contextlib import contextmanager
from pathlib import Path

import pandas as pd

from utils.fov_ingestion.writer import digest

from . import recipe
from .crops import CropPolicy
from .progress import stage
from .runner import extract, run_spec
from .sampling import SamplingPolicy, prepare_plan, sampling_summary, select_fovs
from .sources import common_channels, open_collection, source_descriptions
from .writer import atomic_json

DEFAULT_STRATA = recipe.STRATA
DEFAULT_SAMPLING = SamplingPolicy(
    recipe.MAX_PER_STRATUM, recipe.STRATA, recipe.SEED, recipe.ALLOCATION
)


def report_profiles(
    root, output=None, *, preview_limit=recipe.PREVIEW_LIMIT, seed=recipe.SEED, profilers=None
):
    """Report a single extraction or completed children of a shared pipeline root."""
    from .report import report

    root = Path(root)
    if not (root / "cohort.json").is_file():
        return report(root, output, preview_limit=preview_limit, seed=seed)
    names = (
        list(profilers)
        if profilers is not None
        else [name for name in ("morphem", "cp") if (root / name / "_SUCCESS").is_file()]
    )
    if not names:
        raise ValueError("No completed backend runs to report")
    results = {}
    for name in names:
        print(f"[report] Starting {name} report", flush=True)
        destination = None if output is None else Path(output) / name
        results[name] = report(root / name, destination, preview_limit=preview_limit, seed=seed)
    return results


def _check_destination(path, spec, *, filename="run.json", lock=".profile.lock"):
    if path.exists() and not path.is_dir():
        raise ValueError(f"{path}: output must be a directory")
    ancestor = path
    while not ancestor.exists():
        ancestor = ancestor.parent
    if not ancestor.is_dir() or not os.access(ancestor, os.W_OK | os.X_OK):
        raise ValueError(f"{path}: output is not writable")
    if lock and (path / lock).exists():
        raise ValueError(f"{path}: profiling is already locked")
    saved = path / filename
    if saved.exists():
        if json.loads(saved.read_text()) != spec:
            raise ValueError(f"{path}: different inputs/configuration; use a new directory")
    elif path.exists() and any(p.name != ".pipeline.lock" for p in path.iterdir()):
        raise ValueError(f"{path}: nonempty output without {filename}")


@contextmanager
def _pipeline_lock(root):
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".pipeline.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def run(
    reference,
    sources,
    output,
    profilers,
    *,
    source_labels=None,
    channels=None,
    fov_ids=None,
    crop_policy=None,
    sampling_policy=DEFAULT_SAMPLING,
    sampling_plan=None,
    batch_size=recipe.BATCH_SIZE,
    workers=1,
    threads_per_worker=1,
    dry_run=False,
    no_report=False,
    preview_limit=recipe.PREVIEW_LIMIT,
    seed=recipe.SEED,
):
    """Prepare the cohort once, check all destinations, then run each backend."""
    collections = [open_collection(reference), *map(open_collection, sources)]
    reference = collections[0]
    output = Path(output).resolve()
    if not profilers or set(profilers) - {"morphem", "cp"}:
        raise ValueError("Select morphem and/or cp profilers")
    if preview_limit < 1:
        raise ValueError("preview_limit must be positive")
    ids = select_fovs(collections, fov_ids)
    channels = common_channels(collections) if channels is None else list(channels)
    crop_policy = crop_policy or CropPolicy()
    labels = (
        list(source_labels)
        if source_labels is not None
        else [
            s.spec.get("label")
            or s.spec.get("variant_id")
            or f"{s.spec['dataset_id']} ({s.fingerprint[:8]})"
            for s in collections[1:]
        ]
    )
    # URIs are relative to a backend directory. All backends are siblings.
    with stage(
        "prepare", f"Validating {len(ids):,} FOVs across {len(collections)} source catalogs"
    ):
        source_specs = source_descriptions(collections, output, ids, channels, labels)
    for entry in source_specs:
        entry["uri"] = str(Path("..") / entry["uri"])
    cohort = {
        "version": "profiling-cohort-v1",
        "reference_fingerprint": reference.fingerprint,
        "sources": [
            {"fingerprint": s.fingerprint, "label": label}
            for s, label in zip(collections[1:], labels)
        ],
        "channels": channels,
        "fov_ids": ids,
        "crop_policy": crop_policy.descriptor(),
    }
    shared = output / "sampling_plan.parquet"
    saved_config = output / "cohort.json"
    if (
        sampling_policy is not None
        and sampling_plan is None
        and shared.is_file()
        and saved_config.is_file()
    ):
        # Completed collection fingerprints identify the masks and object tables.
        # Compare the entire study request before trusting its persisted plan.
        with stage("prepare", "Checking saved cohort and reusing its sampling plan"):
            cohort["selection"] = sampling_policy.descriptor()
            saved = json.loads(saved_config.read_text())
            expected_digest = saved.pop("plan_digest")
            if saved != cohort:
                raise ValueError(f"{output}: different inputs/configuration; use a new directory")
            plan = pd.read_parquet(shared)
            cohort["plan_digest"] = digest(plan.to_json())
            if cohort["plan_digest"] != expected_digest:
                raise ValueError("Saved sampling plan differs from requested cohort")
    else:
        plan, cohort["selection"] = prepare_plan(
            reference, ids, crop_policy, sampling_policy, sampling_plan, seed
        )
        with stage("prepare", "Recording shared plan identity"):
            cohort["plan_digest"] = digest(plan.to_json())
    print(
        f"[prepare] Shared cohort ready | {int(plan.selected.sum()):,} selected nuclei", flush=True
    )
    specs = {}
    for name, profiler in profilers.items():
        specs[name] = run_spec(
            source_specs,
            ids,
            channels,
            crop_policy,
            profiler,
            batch_size,
            workers if name == "cp" else 1,
            threads_per_worker,
            plan,
            {"reused_plan": True},
            plan_digest=cohort["plan_digest"],
        )

    def check_outputs():
        _check_destination(output, cohort, filename="cohort.json", lock=None)
        if shared.exists() and digest(pd.read_parquet(shared).to_json()) != cohort["plan_digest"]:
            raise ValueError("Saved sampling plan differs from requested cohort")
        for name, spec in specs.items():
            _check_destination(output / name, spec)

    if dry_run:
        check_outputs()
        return {"cohort": cohort, "profiles": specs}
    _check_destination(output, cohort, filename="cohort.json", lock=None)
    with _pipeline_lock(output):
        with stage("prepare", "Validating destinations and saving shared cohort"):
            check_outputs()
            if not saved_config.exists():
                atomic_json(saved_config, cohort)
            if not shared.exists():
                temporary = shared.with_suffix(".parquet.tmp")
                plan.to_parquet(temporary, index=False)
                temporary.replace(shared)
            summary = output / "sampling_summary.parquet"
            temporary = summary.with_suffix(".parquet.tmp")
            sampling_summary(plan).to_parquet(temporary, index=False)
            temporary.replace(summary)
        results = {}
        for name, profiler in profilers.items():
            results[name] = extract(
                collections,
                output / name,
                profiler,
                crop_policy,
                specs[name],
                plan,
                workers if name == "cp" else 1,
                threads_per_worker,
            )
        if not no_report:
            report_profiles(output, preview_limit=preview_limit, seed=seed, profilers=profilers)
    return results
