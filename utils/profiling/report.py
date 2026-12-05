"""Bounded, paired diagnostic previews of completed profile runs (no pixel reads).

Only the selected nucleus cohort is embedded; CP cells are its unique matched
cells. Coordinates are illustrative, not measurements or comparable across maps.
Plotting, sklearn and UMAP are imported only when a non-degenerate map is needed.
"""

from __future__ import annotations

import hashlib
import json
import os
from importlib.metadata import version
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from utils.fov_ingestion.collection import MicroscopyCollection
from utils.fov_ingestion.writer import digest
from utils.profiling.writer import atomic_json

STRATA = ["cell_line", "seeding_density", "plate"]
IDENTITY = ["fov_id", "object_id"]
SCOPES = {"geometry": 0, "single_channel": 1, "channel_pair": 2}
CAVEAT = (
    "Illustrative nested sampled objects, not statistical evidence. Maps are fitted "
    "separately by backend/compartment; their coordinate scales are not comparable. "
    "CP pair QC may reduce the shared starting cohort. Fixed-mask geometry is excluded."
)


def _file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _inside(root, uri, folder=None):
    path = (root / uri).resolve()
    if not path.is_relative_to(root / folder if folder else root):
        raise ValueError(f"Path outside profiling run: {uri}")
    return path


def _indexed(frame, keys):
    result = frame.set_index(keys)
    if not result.index.is_unique or frame[keys].isna().any().any():
        raise ValueError(f"Duplicate or missing catalog identities: {keys}")
    return result


def select_preview(anchors, preview_limit=1000, seed=42):
    """Global budget, round-robin strata and FOVs; independent of backend/row order."""
    if isinstance(preview_limit, bool) or not isinstance(preview_limit, int) or preview_limit < 1:
        raise ValueError("preview_limit must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer in [0, 2**32)")
    if anchors.duplicated(IDENTITY).any() or anchors[IDENTITY + STRATA].isna().any().any():
        raise ValueError("Duplicate identities or missing preview strata")
    ranked = anchors.sort_values(IDENTITY).copy()
    if ranked.empty:
        return ranked.reset_index(drop=True)
    groups = ranked.groupby(STRATA, observed=True, sort=True)
    if len(groups) > preview_limit:
        raise ValueError("preview_limit cannot cover all strata; increase the preview budget")
    chunks = []
    for rank, (_, group) in enumerate(groups):
        group = group.copy()
        group["_object_rank"] = [digest([seed, f, o]) for f, o in group[IDENTITY].values]
        group["_fov_rank"] = [digest([seed, f]) for f in group.fov_id]
        group = group.sort_values(["_object_rank", *IDENTITY])
        group["_fov_round"] = group.groupby("fov_id").cumcount()
        group = group.sort_values(["_fov_round", "_fov_rank", *IDENTITY])
        group["_round"] = np.arange(len(group))
        group["_stratum"] = rank
        chunks.append(group)
    chosen = pd.concat(chunks).sort_values(["_round", "_stratum"]).head(preview_limit)
    return chosen[anchors.columns].sort_values(IDENTITY).reset_index(drop=True)


def _inspect(root):
    spec = json.loads((root / "run.json").read_text())
    if (root / "_SUCCESS").read_text().strip() != digest(spec):
        raise ValueError("Profiling completion marker does not match run.json")
    if (
        spec["profile_run_id"]
        != "profile_" + digest({k: v for k, v in spec.items() if k != "profile_run_id"})[:24]
    ):
        raise ValueError("Profile run identity mismatch")
    cp = spec["profiler"]["name"] == "cp_measure"
    if not cp and spec["profiler"]["name"] != "morphem":
        raise ValueError("Preview supports MorphEm and CP profile runs only")
    for values in (spec["fov_ids"], spec["channels"], spec["profiler"]["feature_names"]):
        if not values or len(set(values)) != len(values):
            raise ValueError("Empty or duplicate run identities")
    sources = spec["sources"]
    if not sources or any(
        len({s[key] for s in sources}) != len(sources) for key in ("source_id", "fingerprint")
    ):
        raise ValueError("Empty or duplicate sources")
    refs = [s for s in sources if s["fingerprint"] == spec["reference_fingerprint"]]
    if len(refs) != 1 or refs[0]["variant_id"] != "reference":
        raise ValueError("Expected one explicit reference source")
    sources = [refs[0], *(s for s in sources if s is not refs[0])]
    collections, enriched, hashes = {}, [], {}
    metadata = None
    for source in sources:
        sid = source["source_id"]
        col = MicroscopyCollection(root / source["uri"])
        if (
            col.fingerprint != source["fingerprint"]
            or col.spec["dataset_id"] != source["dataset_id"]
        ):
            raise ValueError("Source fingerprint/dataset provenance mismatch")
        expected_variant = (
            "reference"
            if source is sources[0]
            else col.spec.get("variant_id", "source_" + col.fingerprint[:24])
        )
        if expected_variant != source["variant_id"]:
            raise ValueError("Source variant provenance mismatch")
        current = _indexed(col.metadata(), ["fov_id"]).loc[spec["fov_ids"], STRATA]
        if current.isna().any().any():
            raise ValueError("Missing biological metadata")
        transform = col.spec.get("transform", {})
        if metadata is None:
            metadata = current
            label = "Reference"
        else:
            pd.testing.assert_frame_equal(metadata, current, check_dtype=False)
            if col.spec.get("reference_fingerprint") != spec["reference_fingerprint"] or (
                transform.get("mask_policy", col.spec.get("mask_policy")) != "fixed_reference"
            ):
                raise ValueError("Source must declare exact reference and fixed-reference masks")
            label = str(source.get("label") or col.spec.get("label") or source["variant_id"])
            if transform.get("name") and transform["name"] not in label:
                label = f"{transform['name']}: {label}"
        enriched.append({**source, "label": label, "transform": transform})
        collections[sid] = col
        for name in ("collection.json", "_SUCCESS", "fovs.parquet", "image_registry.parquet"):
            hashes[f"source/{sid}/{name}"] = _file_hash(col.root / name)
    manifest = _indexed(pd.read_parquet(root / "manifest.parquet"), ["fov_id", "source_id"])
    expected = {(f, s["source_id"]) for f in spec["fov_ids"] for s in sources}
    if set(manifest.index) != expected or manifest.feature_uri.duplicated().any():
        raise ValueError("Manifest must uniquely cover every source/FOV")
    counts = manifest[["n_rows", "n_nuclei", "n_eligible"]].to_numpy()
    if not np.isfinite(counts).all() or (counts < 0).any() or (counts != counts.astype(int)).any():
        raise ValueError("Invalid manifest counts")
    anchors = pd.read_parquet(root / "anchors.parquet")
    if anchors.duplicated(IDENTITY).any() or anchors[IDENTITY].isna().any().any():
        raise ValueError("Duplicate or missing anchor identities")
    if set(anchors.fov_id) - set(spec["fov_ids"]) or not anchors.compartment.eq("nuclei").all():
        raise ValueError("Unexpected anchor FOV/compartment")
    if anchors.eligible.isna().any() or not anchors.eligible.isin([True, False]).all():
        raise ValueError("Invalid anchor eligibility")
    if "selected" in anchors and not anchors.selected.equals(anchors.eligible):
        raise ValueError("Eligible anchors differ from selected cohort")
    if "sampling" in spec:
        plan = pd.read_parquet(root / "sampling_plan.parquet")
        if digest(plan.to_json()) != spec["sampling"]["plan_digest"]:
            raise ValueError("Saved sampling plan changed")
        pd.testing.assert_frame_equal(plan, anchors, check_dtype=False)
        hashes["sampling_plan.parquet"] = _file_hash(root / "sampling_plan.parquet")
    for name in ("run.json", "anchors.parquet"):
        hashes[name] = _file_hash(root / name)
    # Resume changes timing/resumed flags, not scientific inputs.
    columns = ["feature_uri", "fingerprint", "n_rows", "n_nuclei", "n_eligible"]
    hashes["manifest"] = digest(manifest[columns].sort_index().reset_index().to_json())
    for (fid, sid), record in manifest.iterrows():
        local = pd.read_parquet(_inside(root, f"anchors/{fid}.parquet", "anchors"))
        pd.testing.assert_frame_equal(
            local.reset_index(drop=True),
            anchors.loc[anchors.fov_id.eq(fid)].reset_index(drop=True),
            check_dtype=False,
        )
        if record.n_nuclei != len(local) or record.n_eligible != int(local.eligible.sum()):
            raise ValueError("Manifest/anchor count mismatch")
        path = _inside(root, record.feature_uri, "shards")
        done = json.loads((path.parent / "complete.json").read_text())
        for key in columns + ["source_id", "fov_id"]:
            value = {"source_id": sid, "fov_id": fid}.get(key, record.get(key))
            if done[key] != value:
                raise ValueError(f"Shard commit/manifest mismatch: {key}")
        fingerprint = digest(
            [spec["profile_run_id"], collections[sid].spec["items"][fid], local.to_json()]
        )
        if done["fingerprint"] != fingerprint:
            raise ValueError("Shard fingerprint/anchor provenance mismatch")
        hashes[record.feature_uri] = _file_hash(path)
        hashes[f"anchors/{fid}.parquet"] = _file_hash(root / "anchors" / f"{fid}.parquet")
    catalog = None
    if cp:
        catalog = pd.read_parquet(root / "feature_catalog.parquet").sort_values("feature_index")
        pd.testing.assert_frame_equal(
            catalog.reset_index(drop=True),
            pd.DataFrame(spec["profiler"]["feature_catalog"])
            .sort_values("feature_index")
            .reset_index(drop=True),
            check_dtype=False,
        )
        if not np.array_equal(catalog.feature_index, np.arange(len(catalog))) or (
            catalog.feature_name.tolist() != spec["profiler"]["feature_names"]
            or set(catalog.scope) - set(SCOPES)
        ):
            raise ValueError("Invalid CP feature catalog")
        compartments = spec["profiler"]["settings"]["compartments"]
        if (
            not compartments
            or len(set(compartments)) != len(compartments)
            or (set(compartments) - {"nuclei", "cells"})
        ):
            raise ValueError("Invalid CP compartments")
        hashes["feature_catalog.parquet"] = _file_hash(root / "feature_catalog.parquet")
    return spec, enriched, metadata, manifest, anchors, collections, catalog, hashes


def _contexts(channels, catalog):
    """Expand only applicable scope columns, exactly as the CP table reader does."""
    if catalog is None:
        return {(c,): None for c in channels}
    contexts = [(), *((c,) for c in channels), *combinations(channels, 2)]
    return {
        context: catalog.loc[catalog.scope.map(SCOPES).eq(len(context))].feature_index.to_numpy()
        for context in contexts
        if catalog.scope.map(SCOPES).eq(len(context)).any()
    }


def _objects(anchors, compartment):
    if compartment == "nuclei":
        return anchors[IDENTITY].copy()
    return (
        anchors[["fov_id", "matched_cell_id"]]
        .dropna()
        .rename(columns={"matched_cell_id": "object_id"})
        .drop_duplicates()
        .sort_values(IDENTITY)
    )


def _assemble(root, spec, sources, metadata, manifest, anchors, collections, catalog, selected):
    """Validate one FOV shard at a time; retain at most preview_limit objects/source."""
    cp = catalog is not None
    compartments = spec["profiler"]["settings"]["compartments"] if cp else ["nuclei"]
    contexts = _contexts(spec["channels"], catalog)
    dimension = len(spec["profiler"]["feature_names"])
    features = []
    for ctx, indices in contexts.items():
        if cp and not ctx:
            continue  # Fixed-mask geometry is validated but never embedded.
        for i in indices if cp else range(dimension):
            features.append(
                {
                    "name": json.dumps([*ctx, spec["profiler"]["feature_names"][i]]),
                    "scope": catalog.iloc[i].scope if cp else "single_channel",
                }
            )
    features = pd.DataFrame(features, columns=["name", "scope"])
    objects, arrays, rows = {}, {}, {}
    for comp in compartments:
        objects[comp] = _objects(selected, comp).reset_index(drop=True)
        n = len(objects[comp])
        arrays[comp] = np.empty((n * len(sources), len(features)), dtype=np.float64)
        frames = []
        for source in sources:
            frame = objects[comp].merge(metadata.reset_index(), on="fov_id", validate="many_to_one")
            frame["compartment"] = comp
            frame["reference_row"] = np.arange(n)
            frame["source_id"], frame["source_label"] = source["source_id"], source["label"]
            frames.append(frame)
        rows[comp] = pd.concat(frames, ignore_index=True)
    reference = collections[sources[0]["source_id"]]
    ref_fovs = reference.fovs.set_index("fov_id")
    for fid in spec["fov_ids"]:
        eligible = anchors.loc[anchors.fov_id.eq(fid) & anchors.eligible].copy()
        ref_images = _indexed(
            reference.images.loc[
                reference.images.fov_id.eq(fid) & reference.images.role.eq("intensity")
            ],
            ["channel"],
        ).loc[spec["channels"]]
        for si, source in enumerate(sources):
            sid = source["source_id"]
            collection = collections[sid]
            fov = collection.fovs.set_index("fov_id").loc[fid]
            if fov.mask_set_id != ref_fovs.loc[fid, "mask_set_id"]:
                raise ValueError("Source/reference mask identity differs")
            registry = _indexed(
                collection.images.loc[
                    collection.images.fov_id.eq(fid) & collection.images.role.eq("intensity")
                ],
                ["channel"],
            ).loc[spec["channels"]]
            if registry.reference_image_id.tolist() != ref_images.image_id.tolist():
                raise ValueError("Source/reference image registry mismatch")
            record = manifest.loc[(fid, sid)]
            table = pd.read_parquet(_inside(root, record.feature_uri, "shards"))
            if len(table) != record.n_rows:
                raise ValueError("Shard row count differs from manifest")
            for name, value in {
                "profile_run_id": spec["profile_run_id"],
                "feature_set_id": spec["feature_set_id"],
                "source_id": sid,
                "dataset_id": source["dataset_id"],
                "variant_id": source["variant_id"],
                "fov_id": fid,
                "mask_set_id": ref_fovs.loc[fid, "mask_set_id"],
            }.items():
                if not table[name].eq(value).all():
                    raise ValueError(f"Shard provenance mismatch: {name}")
            table["context"] = table.channels.map(tuple)
            if (
                table.object_id.isna().any()
                or table.duplicated(["compartment", "object_id", "context"]).any()
            ):
                raise ValueError("Duplicate or missing object/context identity")
            if set(table.compartment) - set(compartments) or set(table.context) - set(contexts):
                raise ValueError("Unexpected compartment/channel context")
            if cp and table.crop_id.notna().any():
                raise ValueError("CP full-object profiles require null crop_id")
            for comp in compartments:
                expected = _objects(eligible, comp).object_id
                chosen = objects[comp].loc[objects[comp].fov_id.eq(fid)]
                offset = 0
                for ctx, indices in contexts.items():
                    group = table.loc[
                        table.compartment.eq(comp)
                        & table.context.map(lambda value, ctx=ctx: value == ctx)
                    ].set_index("object_id")
                    if set(group.index) != set(expected):
                        raise ValueError("Missing/extra paired object/channel observation")
                    for field, values in (
                        ("image_ids", registry.loc[list(ctx)].image_id.tolist()),
                        ("reference_image_ids", ref_images.loc[list(ctx)].image_id.tolist()),
                    ):
                        if not group[field].map(lambda v, values=values: list(v) == values).all():
                            raise ValueError(f"Image provenance mismatch: {field}")
                    for field, value in (
                        ("channel", ctx[0] if len(ctx) == 1 else None),
                        ("image_id", registry.loc[ctx[0], "image_id"] if len(ctx) == 1 else None),
                        (
                            "reference_image_id",
                            ref_images.loc[ctx[0], "image_id"] if len(ctx) == 1 else None,
                        ),
                    ):
                        if not (
                            group[field].isna() if value is None else group[field].eq(value)
                        ).all():
                            raise ValueError(f"Scalar image attribution mismatch: {field}")
                    if not cp and not group.crop_id.equals(
                        eligible.set_index("object_id").crop_id.reindex(group.index)
                    ):
                        raise ValueError("Unmatched nucleus/crop identity")
                    values = np.stack(group.features) if len(group) else np.empty((0, dimension))
                    if values.shape != (len(group), dimension):
                        raise ValueError("Invalid feature vector shape")
                    if cp:
                        outside = np.ones(dimension, dtype=bool)
                        outside[indices] = False
                        if not np.isnan(values[:, outside]).all():
                            raise ValueError("Non-NaN values outside catalog scope")
                        if not ctx:
                            continue
                        values = values[:, indices]
                    elif not np.isfinite(values).all():
                        raise ValueError("Nonfinite MorphEm features")
                    positions = group.index.get_indexer(chosen.object_id)
                    destination = si * len(objects[comp]) + chosen.index.to_numpy()
                    arrays[comp][destination, offset : offset + values.shape[1]] = values[positions]
                    offset += values.shape[1]
    return rows, arrays, features


def clean_cp(values, rows, features, reference_id):
    """Reference-only 20% feature filter, 30% whole-pair QC, then refit variance."""
    values = np.array(values, dtype=np.float64, copy=True)
    values[~np.isfinite(values)] = np.nan
    refs = rows.source_id.eq(reference_id).to_numpy()
    decisions = features.copy()
    qc = rows.copy()
    if not refs.any() or not values.shape[1]:
        return rows.iloc[:0], values[:0, :0], decisions, qc, {}, "no reference objects/features"
    reference = values[refs]
    missing = np.isnan(reference).mean(axis=0)
    variance = np.zeros(values.shape[1])
    observed = np.isfinite(reference).any(axis=0)
    variance[observed] = np.nanvar(reference[:, observed], axis=0)
    keep = (missing <= 0.2) & (variance > 0) & np.isfinite(variance)
    keep &= ~features.scope.eq("geometry").to_numpy()
    decisions["reference_missing_rate"] = missing
    decisions["reference_variance"] = variance
    decisions["retained_before_pair_qc"] = keep
    decisions["retained"] = False
    decisions["reason"] = np.select(
        [features.scope.eq("geometry"), missing > 0.2, variance <= 0],
        ["geometry_excluded", "reference_missingness", "zero_reference_variance"],
        default="retained",
    )
    if not keep.any():
        return rows.iloc[:0], values[:0, :0], decisions, qc, {}, "no reference-variable features"
    columns = np.flatnonzero(keep)
    qc["nonfinite_fraction"] = np.isnan(values[:, columns]).mean(axis=1)
    qc["fails_object_qc"] = qc.nonfinite_fraction.gt(0.3)
    excluded = set(qc.loc[qc.fails_object_qc, "reference_row"])
    qc["pair_excluded"] = qc.reference_row.isin(excluded)
    retain_rows = ~qc.pair_excluded.to_numpy()
    reference = values[refs & retain_rows][:, columns]
    if len(reference) < 2:
        return (
            rows.iloc[:0],
            values[:0, :0],
            decisions,
            qc,
            {},
            "fewer than two reference objects after QC",
        )
    post_variance = np.zeros(len(columns))
    observed = np.isfinite(reference).any(axis=0)
    post_variance[observed] = np.nanvar(reference[:, observed], axis=0)
    post_keep = (post_variance > 0) & np.isfinite(post_variance)
    decisions.loc[columns, "post_qc_reference_variance"] = post_variance
    decisions.loc[columns[~post_keep], "reason"] = "zero_reference_variance_after_pair_qc"
    columns = columns[post_keep]
    decisions.loc[columns, "retained"] = True
    if not len(columns):
        return (
            rows.iloc[:0],
            values[:0, :0],
            decisions,
            qc,
            {},
            "no reference-variable features after QC",
        )
    reference = reference[:, post_keep]
    medians = np.nanmedian(reference, axis=0)
    imputed = np.where(np.isfinite(reference), reference, medians)
    mean, std = imputed.mean(axis=0), imputed.std(axis=0)
    matrix = values[retain_rows][:, columns]
    matrix = (np.where(np.isfinite(matrix), matrix, medians) - mean) / std
    result = rows.loc[retain_rows].reset_index(drop=True)
    # Retain original reference_row as a stable pair ID, not a compacted row offset.
    model = {
        "column_indices": columns,
        "reference_medians": medians,
        "mean": mean,
        "std": std,
        "n_reference": len(reference),
    }
    return result, matrix, decisions, qc, model, None


def fit_pca95(values):
    """Mean-centered exact SVD; no scaling, whitening or L2 normalization."""
    from sklearn.decomposition import PCA
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=1):
        pca = PCA(n_components=0.95, svd_solver="full").fit(values)
        scores = pca.transform(values)
    return scores, {
        "mean": pca.mean_,
        "components": pca.components_,
        "explained_variance": pca.explained_variance_,
        "explained_variance_ratio": pca.explained_variance_ratio_,
    }


def _plot(rows, sources, folder, space):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    facets = rows[STRATA[:2]].drop_duplicates().sort_values(STRATA[:2])
    # Page facets to keep both image dimensions and live figure memory bounded.
    for page, start in enumerate(range(0, len(facets), 12), 1):
        subset = facets.iloc[start : start + 12]
        fig = Figure(figsize=(12, 3.4 * ((len(subset) + 2) // 3)), layout="constrained")
        FigureCanvasAgg(fig)
        axes = fig.subplots((len(subset) + 2) // 3, 3, squeeze=False).ravel()
        for ax, (line, density) in zip(axes, subset.itertuples(index=False, name=None)):
            panel = rows.loc[rows.cell_line.eq(line) & rows.seeding_density.eq(density)]
            for i, source in enumerate(sources):
                group = panel.loc[panel.source_id.eq(source["source_id"])]
                ax.scatter(
                    group.UMAP1,
                    group.UMAP2,
                    s=8,
                    alpha=0.65,
                    color=f"C{i % 10}",
                    marker=["o", "^", "s", "D"][i // 10 % 4],
                    label=source["label"],
                )
            ax.set(title=f"{line} · density {density}", xlabel="UMAP 1", ylabel="UMAP 2")
            ax.set_xlim(rows.UMAP1.min() - 1, rows.UMAP1.max() + 1)
            ax.set_ylim(rows.UMAP2.min() - 1, rows.UMAP2.max() + 1)
        for ax in axes[len(subset) :]:
            ax.set_visible(False)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(
            handles, labels, loc="outside lower center", ncol=min(4, len(sources)), fontsize=7
        )
        fig.suptitle(f"{space}: joint reference + source diagnostic preview")
        fig.savefig(folder / f"preview_{page}.png", dpi=140)
        fig.clear()


def _embed(values, rows, sources, folder, space, seed):
    rows.to_parquet(folder / "profiles.parquet", index=False)
    reason = None
    if rows.reference_row.nunique() < 2 or len(values) < 4:
        reason = "too few objects/profiles (need >=2 objects and >=4 profiles)"
    elif not values.shape[1]:
        reason = "no usable features"
    elif not np.isfinite(values).all():
        raise ValueError("Nonfinite prepared features")
    elif not np.any(np.var(values, axis=0) > 0):
        reason = "zero total variance"
    if reason:
        return {"status": "skipped", "reason": reason, "n_profiles": len(rows)}
    scores, model = fit_pca95(values)
    np.savez(folder / "pca_model.npz", **model)
    np.save(folder / "pca_scores.npy", scores)
    from umap import UMAP

    settings = {
        "n_neighbors": min(30, len(scores) - 1),
        "min_dist": 0.15,
        "n_components": 2,
        "random_state": seed,
        "transform_seed": seed,
        "n_jobs": 1,
        "init": "random",
        "metric": "euclidean",
    }
    coordinates = UMAP(**settings).fit_transform(scores)
    if not np.isfinite(coordinates).all():
        raise ValueError("UMAP produced nonfinite coordinates")
    result = rows.copy()
    result[["UMAP1", "UMAP2"]] = coordinates
    result.to_parquet(folder / "coordinates.parquet", index=False)
    atomic_json(folder / "umap_parameters.json", settings)
    _plot(result, sources, folder, space)
    return {
        "status": "complete",
        "n_profiles": len(rows),
        "n_objects": rows.reference_row.nunique(),
        "n_features": values.shape[1],
        "n_pca_components": scores.shape[1],
    }


def report(run, output=None, *, preview_limit=1000, seed=42):
    """Render/reuse a completed run's preview; return its JSON-compatible summary.

    Default destination is ``run/report``. Incompatible or corrupted completed
    reports are rejected; an interrupted matching request can be rebuilt in place.
    Extraction markers are never modified. Peak feature memory is one FOV shard
    plus O(preview_limit * sources * expanded_features), not the full run matrix.
    """
    root = Path(run).resolve()
    output = (root / "report" if output is None else Path(output)).resolve()
    if (
        output == root
        or output in root.parents
        or any(output.is_relative_to(root / name) for name in ("shards", "anchors", "warnings"))
    ):
        raise ValueError("Report output must be separate from extraction artifacts")
    spec, sources, metadata, manifest, anchors, collections, catalog, hashes = _inspect(root)
    for collection in collections.values():
        if (
            output == collection.root
            or output in collection.root.parents
            or collection.root in output.parents
        ):
            raise ValueError("Report output must be separate from image collections")
    eligible = (
        anchors.loc[anchors.eligible]
        .drop(columns=STRATA, errors="ignore")
        .merge(metadata.reset_index(), on="fov_id", validate="many_to_one")
    )
    selected = select_preview(eligible, preview_limit, seed)
    request = {
        "version": "profile-preview-v1",
        "run": str(root),
        "input_hashes": hashes,
        "preview_limit": preview_limit,
        "seed": seed,
        "sources": sources,
        "selection_hash": digest(selected[IDENTITY].to_json()),
        "preprocessing": {
            "reference_feature_missing": 0.2,
            "pair_missing": 0.3,
            "pca_variance": 0.95,
            "geometry": "excluded",
        },
        "packages": {
            p: version(p) for p in ("numpy", "pandas", "scikit-learn", "umap-learn", "matplotlib")
        },
    }
    output.mkdir(parents=True, exist_ok=True)
    lock = output / ".report.lock"
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.close(fd)
    try:
        config = output / "report.json"
        if config.exists():
            if json.loads(config.read_text()) != request:
                raise ValueError(
                    "Report has incompatible inputs/configuration; use a new output directory"
                )
        elif any(p != lock for p in output.iterdir()):
            raise ValueError("Nonempty report output without report.json")
        else:
            atomic_json(config, request)
        marker = output / "_SUCCESS"
        if marker.exists():
            summary = json.loads((output / "summary.json").read_text())
            if marker.read_text().strip() != digest(summary) or summary["request_hash"] != digest(
                request
            ):
                raise ValueError("Report completion marker/config mismatch")
            if any(
                not _inside(output, name).is_file() or _file_hash(_inside(output, name)) != value
                for name, value in summary["output_hashes"].items()
            ):
                raise ValueError("Report output hashes mismatch")
            return summary
        selected.to_parquet(output / "selected_anchors.parquet", index=False)
        coverage = (
            eligible.groupby(STRATA, observed=True).size().rename("available_anchors").to_frame()
        )
        coverage = coverage.join(
            selected.groupby(STRATA, observed=True).size().rename("selected_anchors")
        )
        coverage.fillna(0).to_csv(output / "selection_coverage.csv")
        rows, arrays, features = _assemble(
            root, spec, sources, metadata, manifest, anchors, collections, catalog, selected
        )
        spaces = {}
        for comp, matrix in arrays.items():
            space = f"cp_{comp}" if catalog is not None else "morphem_joint"
            folder = output / space
            folder.mkdir(exist_ok=True)
            frame = rows[comp]
            before = frame.reference_row.nunique()
            reason = None
            features.to_csv(folder / "features.csv", index=False)
            if catalog is not None:
                frame, matrix, decisions, qc, model, reason = clean_cp(
                    matrix, frame, features, sources[0]["source_id"]
                )
                decisions.to_csv(folder / "feature_decisions.csv", index=False)
                qc.to_parquet(folder / "pair_qc.parquet", index=False)
                np.savez(folder / "preprocessing_model.npz", **model)
            if reason:
                frame.to_parquet(folder / "profiles.parquet", index=False)
                result = {"status": "skipped", "reason": reason, "n_profiles": len(frame)}
            else:
                result = _embed(matrix, frame, sources, folder, space, seed)
            spaces[space] = {
                **result,
                "n_objects_before_qc": before,
                "n_objects_retained": frame.reference_row.nunique(),
            }
        # Refuse to certify a report if its extraction inputs changed during fitting.
        if _inspect(root)[-1] != hashes:
            raise ValueError("Report inputs changed during rendering")
        artifacts = {
            str(p.relative_to(output)): _file_hash(p)
            for p in sorted(output.rglob("*"))
            if p.is_file() and p.name not in {".report.lock", "summary.json", "_SUCCESS"}
        }
        summary = {
            "request_hash": digest(request),
            "input_hashes": hashes,
            "selection_hash": request["selection_hash"],
            "n_selected_nuclei": len(selected),
            "spaces": spaces,
            "output_hashes": artifacts,
            "caveat": CAVEAT,
        }
        atomic_json(output / "summary.json", summary)
        (output / "_SUCCESS.tmp").write_text(digest(summary))
        (output / "_SUCCESS.tmp").replace(marker)
        return summary
    finally:
        lock.unlink()


render_report = report
