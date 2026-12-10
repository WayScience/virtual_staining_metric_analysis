"""
Orchestrator that sends one FOV through a backend (cp_measure/morpheme e.g.),
    writes or resumes each source shard, and finalizes the manifest.
Handles parallel execution of FOV processing across multiple sources and threads.
"""

import fcntl
import json
import multiprocessing as mp
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from importlib.metadata import version
from os import getpid

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from utils.fov_ingestion.writer import digest

from . import cp_measure, recipe
from .progress import stage
from .sampling import masks_for, sample


def validate(sources, ids, channels):
    ref = sources[0]
    if not ids or not channels or len(set(channels)) != len(channels):
        raise ValueError("Need common FOVs and distinct channels")
    if ref.spec.get("kind") == "degradation" or len({s.fingerprint for s in sources}) != len(
        sources
    ):
        raise ValueError("Expected an original reference and distinct source collections")
    keys = pd.MultiIndex.from_product([ids, channels], names=["fov_id", "channel"])
    geometry = ["mask_set_id", "height", "width"]
    expected = ref.fovs.set_index("fov_id").loc[ids, geometry]
    for source in sources:
        spec = source.spec
        if source is not ref:
            policy = spec.get("transform", {}).get("mask_policy", spec.get("mask_policy"))
            if spec.get("reference_fingerprint") != ref.fingerprint or policy != "fixed_reference":
                raise ValueError(f"{source.root}: expected fixed masks from this reference")
        if not source.fovs.set_index("fov_id").loc[ids, geometry].equals(expected):
            raise ValueError("Mismatched mask identities or field dimensions")
        images = source.images.loc[source.images.role.eq("intensity")]
        registry = images.set_index(["fov_id", "channel"])
        if not registry.index.is_unique:
            raise ValueError("Duplicate FOV/channel in image registry")
        rows = registry.loc[keys]
        if source is ref:
            original = rows.image_id
        if not rows.reference_image_id.equals(original):
            raise ValueError("Inconsistent image pairing")
        if not (rows.intensity_scale.eq("raw") & rows.normalization_divisor.eq(65535)).all():
            raise ValueError("Expected raw intensities with divisor 65535")


def save_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2))
    tmp.replace(path)


def check(path, config):
    if path.exists() and json.loads(path.read_text()) != config:
        raise ValueError(f"{path}: configuration changed, choose a new output root")


@lru_cache(maxsize=4)
def feature_catalog(root, names):
    """Publish a shared catalog atomically, even when CP workers start together."""
    path = root / "features.json"
    if not path.exists():
        tmp = root / f".features.{getpid()}.tmp"
        tmp.write_text(json.dumps(names))
        try:
            path.hardlink_to(tmp)
        except FileExistsError:
            pass
        finally:
            tmp.unlink()
    check(path, list(names))
    return digest(names)


def profile_field(task, sources, root, channels, threads, model=None):
    fid, anchors = task
    masks = None
    for i, source in enumerate(sources):
        path = root / "shards" / f"{fid}.{i}.parquet"
        label = f"[{root.name}] {fid} | source {i + 1}/{len(sources)}"
        if path.exists():
            if not (root / "features.json").is_file():
                raise ValueError("Missing feature catalog for resumed shards")
            print(f"{label} | resumed", flush=True)
            continue
        planes = source.read_fov(fid, channels=channels, include_masks=False)
        images = {c: planes["intensity", c] for c in channels}
        dims = source.fovs.loc[source.fovs.fov_id.eq(fid), ["height", "width"]].iloc[0]
        if any(x.shape != tuple(dims) for x in images.values()):
            raise ValueError(f"{fid}: unexpected image dimensions")
        if model is None:
            if masks is None:
                masks = masks_for(sources[0], fid)
                objects, _ = sources[0].object_tables(fid)
            with threadpool_limits(threads), warnings.catch_warnings(record=True) as caught:
                blocks = list(cp_measure.measure(images, anchors, masks, objects))
            if caught:
                messages = sorted({str(w.message) for w in caught})
                path.with_suffix(".warnings.txt").write_text("\n".join(messages))
        else:
            blocks = list(model.measure(images, anchors))
        matrix = pd.concat(blocks, axis=1, verify_integrity=True)
        frame = anchors[["object_id"]].reset_index(drop=True)
        frame["features"] = list(matrix.to_numpy(dtype=np.float32))
        frame.attrs["schema_id"] = feature_catalog(root, tuple(matrix.columns))
        frame.attrs["fov_id"] = fid
        frame.attrs["source"] = source.fingerprint
        tmp = path.with_suffix(".tmp")
        frame.to_parquet(tmp, index=False, engine="pyarrow")
        tmp.replace(path)
        print(f"{label} | committed {len(frame):,} nuclei", flush=True)


def init_worker(paths, *settings):
    from utils.fov_ingestion.collection import MicroscopyCollection

    global worker_args
    worker_args = ([MicroscopyCollection(p) for p in paths], *settings)


def worker(task):
    profile_field(task, *worker_args)


def run_backend(args, name, sources, cohort, plan):
    root = args.output / name
    (root / "shards").mkdir(parents=True, exist_ok=True)
    model = None
    if name == "morphem":
        from .morphem import MorphEmProfiler

        path = root / "run.json"
        revision = json.loads(path.read_text())["settings"]["revision"] if path.exists() else None
        with stage(name, "Resolving MorphEm checkpoint"):
            model = MorphEmProfiler(
                revision=revision,
                device=args.device,
                cache_dir=args.cache_dir,
                local_files_only=args.local_files_only,
            )
        settings = {"model": recipe.MORPHEM_MODEL, "revision": model.revision}
    else:
        settings = {
            "version": version("cp-measure"),
            "compartments": list(recipe.COMPARTMENTS),
            "families": list(recipe.CP_FAMILIES),
            "scales": list(recipe.TEXTURE_SCALES),
            "levels": recipe.GRAY_LEVELS,
            "pairs": recipe.CHANNEL_PAIRS,
        }
    spec = {"format": "dense-v1", "backend": name, "cohort": cohort, "settings": settings}
    check(root / "run.json", spec)
    save_json(root / "run.json", spec)
    marker = root / "_SUCCESS"
    marker.unlink(missing_ok=True)
    tasks = plan.groupby("fov_id", sort=True)
    options = root, args.channels, args.threads_per_worker
    with stage(name, f"Profiling {len(tasks):,} FOVs × {len(sources)} sources") as update:
        if name == "cp" and args.workers > 1:
            with ProcessPoolExecutor(
                args.workers,
                mp_context=mp.get_context("spawn"),
                initializer=init_worker,
                initargs=([s.root for s in sources], *options),
            ) as pool:
                pending = [pool.submit(worker, task) for task in tasks]
                for i, future in enumerate(as_completed(pending), 1):
                    future.result()
                    update(f"{i:,}/{len(tasks):,} FOVs")
        else:
            for i, task in enumerate(tasks, 1):
                profile_field(task, sources, *options, model)
                update(f"{i:,}/{len(tasks):,} FOVs")
        if any((s.root / "_SUCCESS").read_text().strip() != s.fingerprint for s in sources):
            raise ValueError("Input changed during profiling")
        marker.write_text(digest(spec))
        update(f"Saved {marker}", announce=True)


def extract(args, sources, labels):
    root = args.output
    ids = sorted(set.intersection(*(set(s.spec["items"]) for s in sources)))
    with stage("prepare", f"Validating {len(ids):,} common FOVs"):
        validate(sources, ids, args.channels)
    if len(set(labels)) != len(labels):
        labels = [f"{label} ({i})" for i, label in enumerate(labels)]
    config = {
        "sources": [s.fingerprint for s in sources],
        "labels": labels,
        "channels": list(args.channels),
        "strata": list(recipe.STRATA),
        "cap": recipe.MAX_PER_STRATUM,
        "seed": args.seed,
        "crop_size": recipe.CROP_SIZE,
        "format": "dense-v1",
    }
    if any(root.is_relative_to(s.root) or s.root.is_relative_to(root) for s in sources):
        raise ValueError("Keep profile outputs separate from image collections")
    if args.dry_run:
        plan = sample(sources[0], ids, args.seed)
        print(f"[prepare] {len(plan):,} selected nuclei | {len(sources)} sources", flush=True)
        return
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".pipeline.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = root / "sampling_plan.parquet"
        identity = root / "cohort.json"
        if identity.exists():
            with stage("prepare", "Checking and reusing saved sampling plan"):
                plan = pd.read_parquet(path)
                check(identity, dict(config, plan_digest=digest(plan.to_json())))
        else:
            if any(p.name != ".pipeline.lock" for p in root.iterdir()):
                raise ValueError("Choose an empty output directory for a new run")
            plan = sample(sources[0], ids, args.seed)
            plan.to_parquet(path, index=False)
            save_json(identity, dict(config, plan_digest=digest(plan.to_json())))
        print(f"[prepare] Shared cohort ready | {len(plan):,} selected nuclei", flush=True)
        for name in args.profilers:
            run_backend(args, name, sources, json.loads(identity.read_text()), plan)
