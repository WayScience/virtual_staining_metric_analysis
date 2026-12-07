"""
Sends each FOV through a backend, writes or resumes each source shard, and finalizes the manifest.
"""

from __future__ import annotations

import json
import os
import shutil
import time
import uuid
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from utils.fov_ingestion.writer import digest

from . import recipe
from .api import FOVContext
from .cp_measure import logged_cp_batches
from .crops import CropPolicy, make_anchors
from .progress import stage
from .sampling import prepare_plan, sampling_summary, select_fovs
from .sources import common_channels, open_collection, source_descriptions
from .writer import atomic_json, feature_schema, feature_table, merge_parquet, run_lock


def profile_collections(
    reference,
    variants,
    output,
    profiler,
    *,
    channels=None,
    fov_ids=None,
    crop_policy=None,
    batch_size=recipe.BATCH_SIZE,
    dry_run=False,
    sampling_policy=None,
    sampling_plan=None,
    workers=1,
    threads_per_worker=1,
    source_labels=None,
):
    """Extract one backend. An omitted sampling policy uses every eligible nucleus."""
    sources = [open_collection(reference), *map(open_collection, variants)]
    output = Path(output).resolve()
    ids = select_fovs(sources, fov_ids)
    channels = common_channels(sources) if channels is None else list(channels)
    crop_policy = crop_policy or CropPolicy()
    source_specs = source_descriptions(sources, output, ids, channels, source_labels)
    if sampling_policy is not None and sampling_plan is not None:
        raise ValueError("Choose either a sampling policy or a saved plan")
    plan = selection = None
    if sampling_policy is not None or sampling_plan is not None:
        plan, selection = prepare_plan(sources[0], ids, crop_policy, sampling_policy, sampling_plan)
    spec = run_spec(
        source_specs,
        ids,
        channels,
        crop_policy,
        profiler,
        batch_size,
        workers,
        threads_per_worker,
        plan,
        selection,
    )
    if dry_run:
        return spec
    return extract(sources, output, profiler, crop_policy, spec, plan, workers, threads_per_worker)


def run_spec(
    source_specs,
    ids,
    channels,
    crop_policy,
    profiler,
    batch_size,
    workers,
    threads_per_worker,
    plan,
    selection,
    *,
    plan_digest=None,
):
    """Record the measurement and cohort identities used to resume a run."""
    if any(type(n) is not int or n < 1 for n in (workers, threads_per_worker, batch_size)):
        raise ValueError("workers, threads_per_worker and batch_size must be positive integers")
    description = json.loads(json.dumps(profiler.describe(), allow_nan=False))
    if workers > 1 and description["name"] != "cp_measure":
        raise ValueError("Only CP supports parallel FOV workers")
    names = description["feature_names"]
    scope = description["input_scope"]
    if not names or len(set(names)) != len(names) or scope not in ("patch", "full_fov"):
        raise ValueError("Invalid profiler feature names or input scope")
    crop = crop_policy.descriptor()
    feature_id = digest([description, crop if scope == "patch" else None])[:24]
    spec = {
        "version": "profile-v1",
        "reference_fingerprint": source_specs[0]["fingerprint"],
        "sources": source_specs,
        "fov_ids": ids,
        "channels": channels,
        "crop_policy": crop,
        "profiler": description,
        "feature_set_id": "features_" + feature_id,
        "batch_size": batch_size,
    }
    if plan is not None:
        spec["sampling"] = {
            "policy": selection,
            "plan_digest": plan_digest or digest(plan.to_json()),
            "n_candidates": len(plan),
            "n_selected": int(plan.selected.sum()),
        }
    spec["profile_run_id"] = "profile_" + digest(spec)[:24]
    return spec


def extract(sources, output, profiler, crop_policy, spec, plan, workers, threads_per_worker):
    reference = sources[0]
    source_specs = spec["sources"]
    ids = spec["fov_ids"]
    description = spec["profiler"]
    start_run = time.perf_counter()
    with run_lock(output, spec):
        with stage(output.name, "Preparing backend output and sampling tables"):
            if plan is not None:
                plan.to_parquet(output / "sampling_plan.parquet.tmp", index=False)
                (output / "sampling_plan.parquet.tmp").replace(output / "sampling_plan.parquet")
                sampling_summary(plan).to_parquet(output / "sampling_summary.parquet", index=False)
            if description.get("feature_catalog"):
                pd.DataFrame(description["feature_catalog"]).to_parquet(
                    output / "feature_catalog.parquet", index=False
                )
            for folder in ("shards", "anchors", "warnings"):
                (output / folder).mkdir(exist_ok=True)
        label = "cp" if description["name"] == "cp_measure" else description["name"]
        total = len(ids) * len(sources)
        records = []
        tasks = _tasks(ids, plan)
        variants = {src["source_id"]: src["variant_id"] for src in source_specs}
        with stage(
            label, f"Profiling {len(ids):,} FOVs × {len(sources)} sources with {workers} worker(s)"
        ) as update:
            count = 0

            remaining = {}

            def on_progress(fid, record):
                # A task keeps ownership of its masks across all source shards.
                # Only the parent receives events and updates the displayed counters.
                nonlocal count
                if record is None:
                    remaining[fid] = len(sources)
                    update(f"{count:,}/{total:,} shards | {len(remaining)} active FOVs")
                    return
                remaining[fid] -= 1
                if remaining[fid] == 0:
                    del remaining[fid]
                count += 1
                status = "resumed" if record["resumed"] else "committed"
                update(
                    f"{count:,}/{total:,} shards | {record['fov_id']} {variants[record['source_id']]} "
                    f"{status} | {record['n_rows']:,} rows | {len(remaining)} active FOVs",
                    announce=True,
                )

            if workers > 1:
                from .parallel import parallel_fovs

                results = parallel_fovs(
                    tasks,
                    reference,
                    sources,
                    output,
                    crop_policy,
                    spec,
                    workers,
                    threads_per_worker,
                    on_progress,
                )
            else:
                results = _serial_fovs(
                    tasks,
                    sources,
                    output,
                    profiler,
                    crop_policy,
                    spec,
                    threads_per_worker,
                    on_progress,
                )
            try:
                for completed in results:
                    records.extend(completed)
            finally:
                results.close()
        with stage(label, "Finalizing anchors, manifest and extraction marker"):
            for source in sources:
                if (source.root / "_SUCCESS").read_text().strip() != source.fingerprint:
                    raise RuntimeError("Image collection changed before profiling completion")
            if plan is None:
                anchor_paths = [output / "anchors" / f"{fid}.parquet" for fid in ids]
                merge_parquet(anchor_paths, output / "anchors.parquet")
            elif (output / "anchors.parquet").is_file():
                # Legacy reports identify this table by its Parquet bytes. Keep
                # its existing row-group layout after confirming the logical rows.
                pd.testing.assert_frame_equal(
                    pd.read_parquet(output / "anchors.parquet"), plan, check_dtype=False
                )
            else:
                # Every FOV used its validated slice of this sorted plan.
                temporary = output / "anchors.parquet.tmp"
                shutil.copyfile(output / "sampling_plan.parquet", temporary)
                temporary.replace(output / "anchors.parquet")
            rank = {
                (fid, src["source_id"]): (i, j)
                for i, fid in enumerate(ids)
                for j, src in enumerate(source_specs)
            }
            records.sort(key=lambda r: rank[r["fov_id"], r["source_id"]])
            manifest = pd.DataFrame(records)
            manifest.to_parquet(output / "manifest.parquet.tmp", index=False)
            (output / "manifest.parquet.tmp").replace(output / "manifest.parquet")
            atomic_json(
                output / "invocation.json",
                {
                    "wall_seconds": time.perf_counter() - start_run,
                    "completed_shards": len(records),
                    "resumed_shards": int(manifest.resumed.sum()),
                    "workers": workers,
                    "threads_per_worker": threads_per_worker
                    if description["name"] == "cp_measure"
                    else None,
                },
            )
            (output / "_SUCCESS.tmp").write_text(digest(spec))
            (output / "_SUCCESS.tmp").replace(output / "_SUCCESS")
    print(f"[{label}] Extraction complete | {output / '_SUCCESS'}", flush=True)
    return manifest


def _tasks(ids, plan):
    if plan is None:
        return ((fid, None) for fid in ids)
    groups = plan.groupby("fov_id", sort=False).indices
    return ((fid, plan.iloc[groups.get(fid, [])].reset_index(drop=True)) for fid in ids)


def _serial_fovs(tasks, sources, output, profiler, crop_policy, spec, threads, on_progress):
    from contextlib import nullcontext

    from threadpoolctl import threadpool_limits

    limits = (
        threadpool_limits(limits=threads)
        if spec["profiler"]["name"] == "cp_measure"
        else nullcontext()
    )
    with limits:
        for fid, selected in tasks:
            yield _profile_fov(
                fid,
                sources[0],
                sources,
                output,
                profiler,
                crop_policy,
                spec,
                selected,
                on_progress=on_progress,
            )


def _profile_fov(
    fid,
    reference,
    sources,
    output,
    profiler,
    crop_policy,
    spec,
    anchors_override=None,
    stop_event=None,
    on_progress=None,
):
    """One task owns one FOV's anchors and all its independent source shards."""
    source_specs = spec["sources"]
    if on_progress is not None:
        on_progress(fid, None)
    records = []
    # A completely resumed FOV only needs its saved plan and shard markers.
    from functools import cache

    @cache
    def reference_data():
        planes = reference.read_fov(fid, channels=[], include_masks=True)
        masks = {kind: planes["labels", kind] for kind in ("nuclei", "cells")}
        objects, relationships = reference.object_tables(fid)
        return masks, objects, relationships

    anchors = anchors_override
    if anchors is None:
        masks, objects, relationships = reference_data()
        anchors = make_anchors(
            fid, objects, relationships, masks["nuclei"], masks["cells"], crop_policy
        )
    anchor_path = output / "anchors" / f"{fid}.parquet"
    if not anchor_path.exists():
        temp = anchor_path.with_suffix(".parquet.tmp")
        anchors.to_parquet(temp, index=False)
        temp.replace(anchor_path)
    else:
        # Detect incompatible anchor edits even when restarting the same run.
        saved = pd.read_parquet(anchor_path)
        pd.testing.assert_frame_equal(saved, anchors, check_dtype=False)
    anchor_json = anchors.to_json()
    for source, source_spec in zip(sources, source_specs):
        if stop_event is not None and stop_event.is_set():
            from concurrent.futures import CancelledError

            raise CancelledError("Profiling stopped between shards")
        record = _source_shard(
            fid,
            reference,
            source,
            source_spec,
            output,
            profiler,
            spec,
            reference_data,
            anchors,
            anchor_json,
        )
        records.append(record)
        if on_progress is not None:
            on_progress(fid, record)
    return records


def _source_shard(
    fid,
    reference,
    source,
    source_spec,
    output,
    profiler,
    spec,
    reference_data,
    anchors,
    anchor_json,
):
    """Write one source/FOV in a staging directory, or reuse its committed shard."""
    run_id, feature_set_id = spec["profile_run_id"], spec["feature_set_id"]
    channels = spec["channels"]
    source_id = source_spec["source_id"]
    unit_id = digest([source_id, fid])[:24]
    unit_fingerprint = digest([run_id, source.spec["items"][fid], anchor_json])
    destination = output / "shards" / unit_id
    if destination.exists():
        done = json.loads((destination / "complete.json").read_text())
        if (
            done["fingerprint"] != unit_fingerprint
            or not (destination / "features.parquet").is_file()
        ):
            raise ValueError("Invalid completed profiling shard")
        return {**done, "resumed": True}
    temp = output / "shards" / ("." + unit_id + "." + uuid.uuid4().hex)
    temp.mkdir()
    start = time.perf_counter()
    try:
        masks, objects, relationships = reference_data()
        before = time.perf_counter()
        planes = source.read_fov(fid, channels=channels, include_masks=False)
        read_seconds = time.perf_counter() - before
        images = {c: planes[("intensity", c)] for c in channels}
        if any(a.shape != masks["nuclei"].shape for a in images.values()):
            raise ValueError("Intensity/reference-mask shapes differ")
        image_rows = source.images.loc[
            source.images.fov_id.eq(fid)
            & source.images.role.eq("intensity")
            & source.images.channel.isin(channels)
        ]
        context = FOVContext(fid, images, image_rows, masks, objects, relationships, anchors)
        common = {
            "profile_run_id": run_id,
            "feature_set_id": feature_set_id,
            "source_id": source_id,
            "dataset_id": source.spec["dataset_id"],
            "variant_id": source_spec["variant_id"],
            "fov_id": fid,
            "mask_set_id": reference.fovs.loc[reference.fovs.fov_id.eq(fid), "mask_set_id"].iloc[0],
        }
        before = time.perf_counter()
        count = _write_batches(
            temp / "features.parquet",
            output / "warnings" / f"{unit_id}.jsonl",
            profiler,
            context,
            spec,
            common,
        )
        profile_seconds = time.perf_counter() - before
        for s in (reference, source):
            if (s.root / "_SUCCESS").read_text().strip() != s.fingerprint:
                raise RuntimeError("Image collection changed during profiling")
        done = {
            "fingerprint": unit_fingerprint,
            "source_id": source_id,
            "fov_id": fid,
            "feature_uri": f"shards/{unit_id}/features.parquet",
            "n_rows": count,
            "n_nuclei": len(anchors),
            "n_eligible": int(anchors.eligible.sum()),
            "read_seconds": read_seconds,
            "profile_write_seconds": profile_seconds,
            "elapsed_seconds": time.perf_counter() - start,
            "resumed": False,
            "worker_pid": os.getpid(),
        }
        atomic_json(temp / "complete.json", done)
        temp.rename(destination)
        return done
    finally:
        if temp.exists():
            shutil.rmtree(temp)


def _write_batches(path, warning_path, profiler, context, spec, common):
    """Stream feature vectors to Parquet and check observation identities."""
    description = spec["profiler"]
    batch_size = spec["batch_size"]
    schema = feature_schema(len(description["feature_names"]))
    count, seen = 0, set()
    batches = profiler.profile_fov(context, batch_size)
    if description["name"] == "cp_measure":
        batches = logged_cp_batches(batches, warning_path, common)
    with pq.ParquetWriter(path, schema, compression="zstd") as writer:
        for batch in batches:
            table = feature_table(
                batch.observations,
                batch.values,
                context,
                common=common,
                schema=schema,
                description=description,
            )
            for obs in batch.observations.to_dict("records"):
                key = (obs["object_id"], obs["crop_id"], tuple(obs["channels"]))
                if key in seen:
                    raise ValueError("Duplicate feature observation")
                seen.add(key)
            writer.write_table(table)
            count += len(table)
    if description["name"] == "morphem":
        expected = {
            (r.object_id, r.crop_id, (channel,))
            for r in context.anchors.loc[context.anchors.eligible.eq(True)].itertuples(index=False)
            for channel in context.images
        }
        if seen != expected:
            raise ValueError("MorphEm output did not cover every eligible nucleus/channel")
    return count
