"""Generic, sequential profiling of explicit sources on one saved reference cohort.

Catalog selection belongs to the CLI, not this pipeline: identity-preserving
prediction collections can use the same source-list API without a new schema.
"""

from __future__ import annotations

import fcntl
import io
import json
import os
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

from utils.fov_ingestion.collection import MicroscopyCollection
from utils.fov_ingestion.writer import digest

from .crops import CropPolicy, make_anchors
from .runner import profile_collections
from .sampling import SamplingPolicy, reuse_plan, sample_anchors, sampling_summary
from .writer import atomic_json

DEFAULT_STRATA = (
    "cell_line",
    "seeding_density",
    "Metadata_Plate",
    "Metadata_Well",
    "Metadata_Site",
)
DEFAULT_SAMPLING = SamplingPolicy(50, DEFAULT_STRATA, 42)


def report_profiles(root, output=None, *, preview_limit=1000, seed=42, profilers=None):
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
    return {
        name: report(
            root / name,
            None if output is None else Path(output) / name,
            preview_limit=preview_limit,
            seed=seed,
        )
        for name in names
    }


def select_fovs(sources, fov_ids=None, *, limit=None, seed=42):
    """Validate the entire explicit selection before applying a deterministic cap."""
    common = set.intersection(*(set(source.spec["items"]) for source in sources))
    ids = sorted(common) if fov_ids is None else list(fov_ids)
    if not ids or len(ids) != len(set(ids)) or set(ids) - common:
        raise ValueError("Select nonempty, unique FOV IDs available in every source")
    if limit is not None:
        if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
            raise ValueError("limit must be positive")
        ids = (
            np.random.default_rng(seed)
            .choice(
                sorted(ids),
                size=min(limit, len(ids)),
                replace=False,
            )
            .tolist()
        )
    return sorted(ids)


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
    batch_size=128,
    workers=1,
    threads_per_worker=1,
    dry_run=False,
    no_report=False,
    preview_limit=1000,
    seed=42,
):
    """Preflight every backend, persist one plan, then extract in mapping order.

    ``profilers`` maps output names to adapter objects. ``sources`` excludes the
    reference. ``sampling_policy=None`` explicitly selects all eligible anchors;
    an external sampling_plan overrides policy and is copied into the shared run.
    Every extraction (including the first) uses the saved-plan runner path.
    """
    reference = (
        reference
        if isinstance(reference, MicroscopyCollection)
        else MicroscopyCollection(reference)
    )
    sources = [
        s if isinstance(s, MicroscopyCollection) else MicroscopyCollection(s) for s in sources
    ]
    if not profilers or any(name not in ("morphem", "cp") for name in profilers):
        raise ValueError("Select morphem and/or cp profilers")
    if preview_limit < 1:
        raise ValueError("preview_limit must be positive")
    output = Path(output).resolve()
    for source in [reference, *sources]:
        if output == source.root or output in source.root.parents or source.root in output.parents:
            raise ValueError("Profile output must be separate from image collections")
    ids = select_fovs([reference, *sources], fov_ids)
    crop_policy = crop_policy or CropPolicy()
    crop_policy.descriptor()
    if channels is None:
        channels = sorted(
            set.intersection(
                *(
                    set(s.images.loc[s.images.role.eq("intensity"), "channel"])
                    for s in [reference, *sources]
                )
            )
        )
    channels = list(channels)
    labels = (
        list(source_labels)
        if source_labels is not None
        else [
            s.spec.get("label")
            or s.spec.get("variant_id")
            or f"{s.spec['dataset_id']} ({s.fingerprint[:8]})"
            for s in sources
        ]
    )
    if len(labels) != len(sources) or any(not isinstance(s, str) or not s for s in labels):
        raise ValueError("Provide one nonempty source label per source")
    candidates = []
    for fid in ids:
        planes = reference.read_fov(fid, channels=[], include_masks=True)
        objects, relationships = reference.object_tables(fid)
        candidates.append(
            make_anchors(
                fid,
                objects,
                relationships,
                planes["labels", "nuclei"],
                planes["labels", "cells"],
                crop_policy,
            )
        )
    candidates = pd.concat(candidates, ignore_index=True)
    if sampling_plan is not None:
        plan = reuse_plan(candidates, sampling_plan)
        if set(plan.reference_fingerprint) != {reference.fingerprint}:
            raise ValueError("Sampling plan belongs to a different reference collection")
        selection = {"reused_plan": True}
    else:
        policy = sampling_policy
        # An uncapped plan still uses the established sampling schema and summary.
        if policy is None:
            metadata = reference.metadata()[["fov_id"]].copy()
            metadata["_all"] = "all"
            policy = SamplingPolicy(max(1, len(candidates)), ("_all",), seed)
        else:
            metadata = reference.metadata()
        selection = {"uncapped": True} if sampling_policy is None else policy.descriptor()
        plan = sample_anchors(candidates, metadata.loc[metadata.fov_id.isin(ids)], policy)
        plan["reference_fingerprint"] = reference.fingerprint
    # Round-trip once so initial and resumed hashing use identical pandas dtypes.
    buffer = io.BytesIO()
    plan.to_parquet(buffer, index=False)
    payload = buffer.getvalue()
    plan = reuse_plan(candidates, io.BytesIO(payload))
    cohort = {
        "version": "profiling-cohort-v1",
        "reference_fingerprint": reference.fingerprint,
        "sources": [
            {"fingerprint": s.fingerprint, "label": label} for s, label in zip(sources, labels)
        ],
        "channels": channels,
        "fov_ids": ids,
        "crop_policy": crop_policy.descriptor(),
        "selection": selection,
        "plan_digest": digest(plan.to_json()),
    }
    shared = output / "sampling_plan.parquet"
    _check_destination(output, cohort, filename="cohort.json", lock=None)
    if shared.exists():
        saved = reuse_plan(candidates, shared)
        if digest(saved.to_json()) != cohort["plan_digest"]:
            raise ValueError("Shared sampling plan differs from requested cohort")
    specs = {}
    common = {
        "channels": channels,
        "fov_ids": ids,
        "crop_policy": crop_policy,
        "batch_size": batch_size,
        "source_labels": labels,
    }
    # The runner supplies authoritative collection, adapter and identity checks.
    # BytesIO avoids even temporary files during dry-run preflight.
    for name, profiler in profilers.items():
        spec = profile_collections(
            reference,
            sources,
            output / name,
            profiler,
            **common,
            sampling_plan=io.BytesIO(payload),
            dry_run=True,
            workers=workers if name == "cp" else 1,
            threads_per_worker=threads_per_worker if name == "cp" else 1,
        )
        _check_destination(output / name, spec)
        specs[name] = spec
    if dry_run:
        return {"cohort": cohort, "profiles": specs}
    with _pipeline_lock(output):
        _check_destination(output, cohort, filename="cohort.json", lock=None)
        for name, spec in specs.items():
            _check_destination(output / name, spec)
        atomic_json(output / "cohort.json", cohort)
        if shared.exists():
            if digest(reuse_plan(candidates, shared).to_json()) != cohort["plan_digest"]:
                raise ValueError("Shared sampling plan changed during preflight")
        else:
            temporary = shared.with_suffix(".parquet.tmp")
            temporary.write_bytes(payload)
            temporary.replace(shared)
        sampling_summary(plan).to_parquet(output / "sampling_summary.parquet.tmp", index=False)
        (output / "sampling_summary.parquet.tmp").replace(output / "sampling_summary.parquet")
        results = {}
        for name, profiler in profilers.items():
            results[name] = profile_collections(
                reference,
                sources,
                output / name,
                profiler,
                **common,
                sampling_plan=shared,
                workers=workers if name == "cp" else 1,
                threads_per_worker=threads_per_worker if name == "cp" else 1,
            )
        if not no_report:
            try:
                report_profiles(output, preview_limit=preview_limit, seed=seed, profilers=profilers)
            except Exception as exc:
                raise RuntimeError(
                    f"Extraction completed in {output}, but reporting failed. "
                    "Use the report subcommand to retry without extraction."
                ) from exc
    return results
