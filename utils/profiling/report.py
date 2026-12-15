"""
Assemble dense profile shards, apply group-local QC, and plot pooled PCA/UMAPs
    to yield preliminary profiling report
"""

import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from . import recipe
from .processing import process_profiles
from .progress import stage

UMAP_FOLDER = Path(__file__).resolve().parents[2] / "2.degradation_profiling/results/umap"
PLOT_KEYS = ("source", "cell_line", "seeding_density")
MANAGED_FILES = [
    "_SUCCESS",
    "profiles.npy",
    "profiles.parquet",
    "features.json",
    "coordinates.parquet",
    "settings.json",
    "qc.json",
    "feature_qc.parquet",
    "object_qc.parquet",
    "source_qc.parquet",
]


def plot_files(label):
    backend, *group = label.split("/")
    stem = "_".join([backend, *reversed(group)])
    return {
        f"umap_{key}.png": UMAP_FOLDER / f"{stem}{'' if key == 'source' else '_' + key}.png"
        for key in PLOT_KEYS
    }


def load_profiles(root, tmp):
    from utils.fov_ingestion.writer import digest

    spec = json.loads((root / "run.json").read_text())
    if spec.get("format") != "dense-v1":
        raise ValueError(f"{root}: Unsupported profile format; start a new dense-v1 run")
    if (root / "_SUCCESS").read_text().strip() != digest(spec):
        raise ValueError(f"{root}: mismatched completion marker")
    backend, cohort = spec["backend"], spec["cohort"]
    plan = pd.read_parquet(root.parent / "sampling_plan.parquet")
    if digest(plan.to_json()) != cohort["plan_digest"]:
        raise ValueError("Sampling plan changed since extraction")
    sources, labels = cohort["sources"], cohort["labels"]
    if plan.empty or plan.duplicated(["fov_id", "object_id"]).any():
        raise ValueError("Expected a nonempty plan with unique nuclei")
    if not sources or len(sources) != len(labels):
        raise ValueError("Invalid sources or labels")
    # Align metadata with the source-major, FOV-major shard order.
    plan = pd.concat([part for _, part in plan.groupby("fov_id", sort=False)])
    names = json.loads((root / "features.json").read_text())
    schema_id = digest(names)
    keep = [j for j, name in enumerate(names) if name.count("/") != 2]
    if not keep:
        raise ValueError("No intensity-dependent features")
    n = len(plan) * len(sources)
    matrix = np.memmap(tmp, mode="w+", dtype="float32", shape=(n, len(keep)))
    offset = 0
    with stage(backend, f"Assembling {n:,} profiles") as update:
        for i, source in enumerate(sources):
            for fid, anchors in plan.groupby("fov_id", sort=False):
                path = root / "shards" / f"{fid}.{i}.parquet"
                frame = pd.read_parquet(path, engine="pyarrow")
                if frame.object_id.tolist() != anchors.object_id.tolist():
                    raise ValueError(f"Object order differs from the sampling plan in {path}")
                if frame.attrs != {"schema_id": schema_id, "fov_id": fid, "source": source}:
                    raise ValueError(f"Wrong source, field or schema in {path}")
                matrix[offset : offset + len(frame)] = np.stack(frame.features)[:, keep]
                offset += len(frame)
                update(f"{offset:,}/{n:,} profiles")
    fields = ["fov_id", "object_id", "matched_cell_id", "cell_line", "seeding_density"]
    meta = plan[fields + [c for c in plan if c.startswith("Metadata_")]]
    rows = [
        meta.assign(source_id=sid, source=label, is_reference=i == 0)
        for i, (sid, label) in enumerate(zip(sources, labels))
    ]
    return backend, pd.concat(rows, ignore_index=True), matrix, len(plan)


def profile_groups(names, backend):
    """CP single-channel compartments only; MorphEm joint plus separate channels."""
    groups = {"joint": list(range(len(names)))} if backend == "morphem" else {}
    for i, name in enumerate(names):
        parts = name.split("/")
        if backend == "cp" and len(parts) != 4:
            continue  # Exclude geometry and channel-pair measurements.
        key = "/".join(parts[:2]) if backend == "cp" else parts[0]
        if any(part in ("", ".", "..") for part in key.split("/")):
            raise ValueError(f"Invalid feature group: {key}")
        if backend == "morphem" and key == "joint":
            key = "channel/joint"  # Keep the channel distinct from the aggregate.
        groups.setdefault(key, []).append(i)
    return groups


def embed(matrix, seed, backend):
    from sklearn.decomposition import PCA
    from threadpoolctl import threadpool_limits
    from umap import UMAP

    n, d = matrix.shape
    # process_profiles supplies finite, nonconstant features.
    with stage(backend, f"PCA | {n:,} profiles × {d:,} features"), threadpool_limits(4):
        pca = PCA(n_components=recipe.PCA_VARIANCE).fit(matrix)
        scores = np.empty((n, pca.n_components_), dtype=np.float32)
        for start in range(0, n, 8192):
            batch = slice(start, start + 8192)
            scores[batch] = pca.transform(matrix[batch])
    with stage(backend, f"Fitting seeded UMAP | {n:,} profiles × {scores.shape[1]:,} PCs"):
        neighbors = min(recipe.UMAP_NEIGHBORS, n - 1)
        xy = UMAP(
            n_neighbors=neighbors,
            min_dist=recipe.UMAP_MIN_DIST,
            random_state=seed,
            init="random",
            n_jobs=1,
        ).fit_transform(scores)
        if not np.isfinite(xy).all():
            raise ValueError("Nonfinite UMAP coordinates")
        return xy


def plot(rows, backend, folder):
    from matplotlib import colormaps
    from matplotlib.figure import Figure

    # Draw all sources in one shuffled collection so no source is always on top.
    order = np.random.default_rng(recipe.SEED).permutation(len(rows))
    x, y = rows[["UMAP1", "UMAP2"]].to_numpy()[order].T
    UMAP_FOLDER.mkdir(parents=True, exist_ok=True)
    for filename, mirror in plot_files(backend).items():
        key = filename.removeprefix("umap_").removesuffix(".png")
        fig = Figure(figsize=(10, 7), layout="constrained")
        ax = fig.subplots()
        codes, labels = pd.factorize(rows[key], sort=True, use_na_sentinel=False)
        palette = "tab10" if len(labels) <= 10 else "tab20" if len(labels) <= 20 else "turbo"
        colors = colormaps[palette].resampled(len(labels))
        ax.scatter(x, y, s=3, alpha=0.5, linewidths=0, c=colors(codes[order]))
        for i, label in enumerate(labels):
            ax.scatter([], [], s=5, color=colors(i), label=str(label))
        ax.set(title=backend, xlabel="UMAP 1", ylabel="UMAP 2", aspect="equal")
        ncols = (len(labels) + 21) // 22
        ax.legend(loc="center left", bbox_to_anchor=(1, 0.5), ncols=ncols, fontsize=8)
        fig.savefig(folder / filename, dpi=160)
        copyfile(folder / filename, mirror)


def report_profiles(root, output=None, seed=recipe.SEED, *, groups=None, no_embed=False):
    """Report selected feature groups, pooling all sources and strata."""
    root = Path(root).resolve()
    if not (root / "run.json").exists():
        children = [root / k for k in ("cp", "morphem") if (root / k / "_SUCCESS").exists()]
        if not children:
            raise ValueError(f"No completed profiles under {root}")
        selected = dict.fromkeys(children, groups)
        if groups is not None:
            available = {}
            for child in children:
                spec = json.loads((child / "run.json").read_text())
                names = json.loads((child / "features.json").read_text())
                names = [name for name in names if name.count("/") != 2]
                available[child] = profile_groups(names, spec["backend"])
            keys = {key for child_groups in available.values() for key in child_groups}
            if not groups or set(groups) - keys:
                raise ValueError(f"Select groups from {sorted(keys)}")
            selected = {
                child: [key for key in groups if key in available[child]] for child in children
            }
        for child in children:
            if selected[child] == []:
                continue
            target = Path(output) / child.name if output else None
            report_profiles(child, target, seed, groups=selected[child], no_embed=no_embed)
        return
    folder = (Path(output) if output else root / "report" / "processed").resolve()
    if folder == root or folder in root.parents or folder.is_relative_to(root / "shards"):
        raise ValueError("Keep derived outputs separate from extraction artifacts")
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("_SUCCESS", "summary.json"):
        (folder / name).unlink(missing_ok=True)
    with TemporaryDirectory(dir=folder) as tmp:
        backend, rows, matrix, n_ref = load_profiles(root, Path(tmp) / "features.dat")
        names = json.loads((root / "features.json").read_text())
        names = [name for name in names if name.count("/") != 2]
        available = profile_groups(names, backend)
        if groups is not None and (not groups or set(groups) - available.keys()):
            raise ValueError(f"Select groups from {list(available)}")
        for key in available if groups is None else dict.fromkeys(groups):
            indices = available[key]
            dest = folder / key
            dest.mkdir(parents=True, exist_ok=True)
            label = f"{backend}/{key}"
            # Clear only managed artifacts; interrupted reports have no success marker.
            for name in [*MANAGED_FILES, *plot_files(label)]:
                (dest / name).unlink(missing_ok=True)
            for mirror in plot_files(label).values():
                mirror.unlink(missing_ok=True)
            block = matrix
            if len(indices) != matrix.shape[1]:
                shape = (len(rows), len(indices))
                block = np.memmap(Path(tmp) / "group.dat", mode="w+", dtype="float32", shape=shape)
                for start in range(0, len(rows), 8192):
                    block[start : start + 8192] = matrix[start : start + 8192, indices]
            with stage(label, "Profile QC"):
                result = process_profiles(
                    block, rows, n_ref, [names[i] for i in indices], backend, dest
                )
            del block
            if result is not None and not no_embed and len(result[0]) >= 4:
                clean_rows, clean_matrix, _, _ = result
                clean_rows[["UMAP1", "UMAP2"]] = embed(clean_matrix, seed, label)
                clean_rows.to_parquet(dest / "coordinates.parquet", index=False)
                plot(clean_rows, label, dest)
                del clean_matrix
            del result
            (dest / "_SUCCESS").write_text("complete\n")
    (folder / "_SUCCESS").write_text("complete\n")
