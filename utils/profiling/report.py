"""Fit one PCA and UMAP per backend across every selected nucleus and source."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from . import recipe
from .progress import stage


def dense_shards(root, spec, plan):
    from utils.fov_ingestion.writer import digest

    groups = plan.groupby("fov_id", sort=False)
    names = json.loads((root / "features.json").read_text())
    schema_id = digest(names)
    # Geometry uses compartment/family/measurement, without a channel.
    keep = [j for j, name in enumerate(names) if name.count("/") != 2]
    columns = [names[j] for j in keep]
    for i, source in enumerate(spec["cohort"]["sources"]):
        for fid, anchors in groups:
            path = root / "shards" / f"{fid}.{i}.parquet"
            frame = pd.read_parquet(path, engine="pyarrow")
            if frame.object_id.tolist() != anchors.object_id.tolist():
                raise ValueError(f"Object order differs from the sampling plan in {path}")
            if frame.attrs != {"schema_id": schema_id, "fov_id": fid, "source": source}:
                raise ValueError(f"Wrong source, field or schema in {path}")
            yield columns, np.stack(frame.features)[:, keep]


def load_profiles(root, tmp):
    from utils.fov_ingestion.writer import digest

    spec = json.loads((root / "run.json").read_text())
    if spec.get("format") != "dense-v1":
        raise ValueError(f"{root}: Unsupported profile format; start a new dense-v1 run")
    if (root / "_SUCCESS").read_text().strip() != digest(spec):
        raise ValueError(f"{root}: mismatched completion marker")
    backend = spec["backend"]
    cohort = spec["cohort"]
    plan = pd.read_parquet(root.parent / "sampling_plan.parquet")
    if digest(plan.to_json()) != cohort["plan_digest"]:
        raise ValueError("Sampling plan changed since extraction")
    sources, labels = cohort["sources"], cohort["labels"]
    if plan.empty or plan.duplicated(["fov_id", "object_id"]).any():
        raise ValueError("Expected a nonempty plan with unique nuclei")
    n = len(plan) * len(sources)
    total = plan.fov_id.nunique() * len(sources)
    offset = 0
    with stage(backend, f"Assembling {n:,} profiles across all strata") as update:
        for i, (names, block) in enumerate(dense_shards(root, spec, plan), 1):
            if i == 1:
                columns = names
                if not columns:
                    raise ValueError("No intensity-dependent features")
                matrix = np.memmap(tmp, mode="w+", dtype="float32", shape=(n, len(names)))
            if names != columns or block.shape[1] != len(columns):
                raise ValueError("Feature schema differs between shards")
            matrix[offset : offset + len(block)] = block
            offset += len(block)
            update(f"{i:,}/{total:,} shards | {offset:,} profiles")
    if offset != n:
        raise ValueError("Incomplete profile matrix")
    fields = ["fov_id", "object_id", "matched_cell_id", "cell_line", "seeding_density"]
    meta = plan[fields + [c for c in plan if c.startswith("Metadata_")]]
    rows = pd.concat(
        [
            meta.assign(source_id=sid, source=label, is_reference=i == 0)
            for i, (sid, label) in enumerate(zip(sources, labels))
        ],
        ignore_index=True,
    )
    return backend, rows, matrix, len(plan)


def prepare_cp(matrix, n_ref, rows):
    """Reference-only filtering and scaling. Keep all sampled pairs and flag missingness."""
    missing = np.zeros(len(matrix), dtype=int)
    used = 0
    # Work in column blocks so the full matrix need not fit in RAM.
    for start in range(0, matrix.shape[1], 64):
        block = matrix[:, start : start + 64]
        ref = block[:n_ref].astype(float)
        keep = np.isnan(ref).mean(axis=0) <= recipe.MAX_FEATURE_MISSING
        if not keep.any():
            continue
        ref = ref[:, keep]
        median = np.nanmedian(ref, axis=0)
        ref = np.where(np.isnan(ref), median, ref)
        mean, std = ref.mean(axis=0), ref.std(axis=0)
        valid = std > 0
        count = int(valid.sum())
        if not count:
            continue
        indices = np.flatnonzero(keep)[valid]
        for first in range(0, len(matrix), 32768):
            batch = slice(first, first + 32768)
            values = block[batch, indices]
            mask = np.isnan(values)
            missing[batch] += mask.sum(axis=1)
            filled = np.where(mask, median[valid], values)
            matrix[batch, used : used + count] = (filled - mean[valid]) / std[valid]
        used += count
    if not used:
        raise ValueError("No reference-variable CP features remain")
    rows["imputed_fraction"] = missing / used
    rows["high_missingness"] = rows.imputed_fraction > 0.30
    return matrix[:, :used]


def embed(matrix, seed, backend):
    from sklearn.decomposition import PCA
    from threadpoolctl import threadpool_limits

    n, d = matrix.shape
    with (
        stage(backend, f"Fitting joint PCA | {n:,} profiles × {d:,} features"),
        threadpool_limits(4),
    ):
        finite = all(np.isfinite(matrix[i : i + 8192]).all() for i in range(0, n, 8192))
        if n < 4 or not finite or not np.any(np.ptp(matrix, axis=0)):
            raise ValueError("UMAP needs at least four finite, nonconstant profiles")
        pca = PCA(n_components=recipe.PCA_VARIANCE, svd_solver="auto").fit(matrix)
        scores = np.empty((n, pca.n_components_), dtype=np.float32)
        for start in range(0, n, 8192):
            batch = slice(start, start + 8192)
            scores[batch] = pca.transform(matrix[batch])
    with stage(backend, f"Fitting seeded UMAP | {n:,} profiles × {scores.shape[1]:,} PCs"):
        from umap import UMAP

        model = UMAP(
            n_neighbors=min(recipe.UMAP_NEIGHBORS, n - 1),
            min_dist=recipe.UMAP_MIN_DIST,
            random_state=seed,
            init="random",
            n_jobs=1,
        )
        xy = model.fit_transform(scores)
        if not np.isfinite(xy).all():
            raise ValueError("Nonfinite UMAP coordinates")
        return xy


def plot(rows, backend, folder):
    from matplotlib import colormaps
    from matplotlib.figure import Figure

    # Randomize draw order so the last source cannot obscure all earlier sources.
    rows = rows.sample(frac=1, random_state=0)
    for key, title in [
        ("source", "Source"),
        ("cell_line", "Cell line"),
        ("seeding_density", "Seeding density"),
    ]:
        fig = Figure(figsize=(10, 7), layout="constrained")
        ax = fig.subplots()
        codes, labels = pd.factorize(rows[key], sort=True, use_na_sentinel=False)
        palette = "tab10" if len(labels) <= 10 else "tab20" if len(labels) <= 20 else "turbo"
        colors = colormaps[palette].resampled(len(labels))
        ax.scatter(
            rows.UMAP1,
            rows.UMAP2,
            s=3 if len(rows) > 50000 else 6,
            alpha=0.5,
            linewidths=0,
            c=colors(codes),
        )
        for i, label in enumerate(labels):
            ax.scatter([], [], s=5, color=colors(i), label=str(label))
        ax.set(title=f"{backend} · {len(rows):,} profiles", xlabel="UMAP 1", ylabel="UMAP 2")
        ax.set_aspect("equal", adjustable="datalim")
        ax.legend(
            title=title,
            loc="center left",
            bbox_to_anchor=(1, 0.5),
            frameon=False,
            markerscale=3,
            ncols=(len(labels) + 21) // 22,
            fontsize=8,
        )
        fig.savefig(folder / f"umap_{key}.png", dpi=160)


def report_profiles(root, output=None, seed=recipe.SEED):
    root = Path(root)
    if not (root / "run.json").exists():
        children = [
            root / name for name in ("cp", "morphem") if (root / name / "_SUCCESS").exists()
        ]
        if not children:
            raise ValueError(f"No completed profiles under {root}")
        for child in children:
            report_profiles(child, Path(output) / child.name if output else None, seed)
        return
    folder = Path(output) if output else root / "report" / "joint"
    folder.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder) as tmp:
        backend, rows, matrix, n_ref = load_profiles(root, Path(tmp) / "features.dat")
        if backend == "cp":
            with stage(backend, "Filtering and scaling CP features using reference nuclei"):
                matrix = prepare_cp(matrix, n_ref, rows)
        rows[["UMAP1", "UMAP2"]] = embed(matrix, seed, backend)
    with stage(backend, f"Writing joint coordinates and plots to {folder}"):
        rows.to_parquet(folder / "coordinates.parquet", index=False)
        settings = {
            "seed": seed,
            "profiles": len(rows),
            "features": matrix.shape[1],
            "pca_variance": recipe.PCA_VARIANCE,
            "min_dist": recipe.UMAP_MIN_DIST,
            "n_neighbors": min(recipe.UMAP_NEIGHBORS, len(rows) - 1),
        }
        (folder / "settings.json").write_text(json.dumps(settings, indent=2))
        plot(rows, backend, folder)
