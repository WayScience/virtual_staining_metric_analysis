"""Read a completed extraction and align each channel block by reference object ID."""

import hashlib
import json
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from utils.fov_ingestion.collection import MicroscopyCollection
from utils.fov_ingestion.writer import digest

from . import recipe
from .progress import stage
from .sources import source_descriptions

IDENTITY = ["fov_id", "object_id"]
STRATA = list(recipe.PREVIEW_STRATA)
SCOPES = ("geometry", "single_channel", "channel_pair")


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inside(root, name):
    path = (root / name).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Unexpected artifact path: {name}")
    return path


@dataclass
class ProfileRun:
    root: Path
    spec: dict
    sources: list
    collections: list
    images: list
    mask_ids: pd.Series
    metadata: pd.DataFrame
    manifest: pd.DataFrame
    anchors: pd.DataFrame
    catalog: pd.DataFrame | None
    hashes: dict
    input_stats: dict

    def check_inputs(self):
        if any(_stamp(path) != stamp for path, stamp in self.input_stats.items()):
            raise ValueError("Report inputs changed during rendering")

    @property
    def compartments(self):
        return (
            self.spec["profiler"]["settings"]["compartments"]
            if self.catalog is not None
            else ["nuclei"]
        )


def _stamp(path):
    stat = path.stat()
    return stat.st_ino, stat.st_size, stat.st_mtime_ns


def load_run(root):
    stamps = {
        root / name: _stamp(root / name) for name in ("_SUCCESS", "manifest.parquet", "run.json")
    }

    def hash_input(path):
        stamps.setdefault(path, _stamp(path))
        return file_hash(path)

    with stage(f"report:{root.name}", "Opening extraction catalogs and checking the cohort"):
        spec = json.loads((root / "run.json").read_text())
        if (root / "_SUCCESS").read_text().strip() != digest(spec):
            raise ValueError("Expected a completed profiling run")
        backend = spec["profiler"]
        if backend["name"] not in ("morphem", "cp_measure"):
            raise ValueError("Previews require a CP or MorphEm extraction")
        sources = spec["sources"]
        collections = [MicroscopyCollection(root / source["uri"]) for source in sources]
        ids, channels = spec["fov_ids"], spec["channels"]
        validated = source_descriptions(collections, root, ids, channels, None)
        if sources[0]["fingerprint"] != spec["reference_fingerprint"]:
            raise ValueError("Run reference differs from the first collection")

        hashes = {}
        metadata_columns = list(dict.fromkeys([*STRATA, "cell_line", "seeding_density"]))
        metadata = collections[0].metadata().set_index("fov_id").loc[ids, metadata_columns]
        if metadata.isna().any().any():
            raise ValueError("Missing biological metadata")
        labels = []
        for source, col, actual in zip(sources, collections, validated):
            if any(
                source[k] != actual[k]
                for k in ("source_id", "fingerprint", "dataset_id", "variant_id")
            ):
                raise ValueError("Source identity differs from extraction")
            pd.testing.assert_frame_equal(
                metadata,
                col.metadata().set_index("fov_id").loc[ids, metadata_columns],
                check_dtype=False,
            )
            transform = col.spec.get("transform", {})
            label = (
                "Reference"
                if col is collections[0]
                else source.get("label") or col.spec.get("label") or source["variant_id"]
            )
            if transform.get("name") and transform["name"] not in label:
                label = f"{transform['name']}: {label}"
            labels.append({**source, "label": label, "transform": transform})
            for name in ("collection.json", "_SUCCESS", "fovs.parquet", "image_registry.parquet"):
                hashes[f"source/{source['source_id']}/{name}"] = hash_input(col.root / name)

        anchors = pd.read_parquet(root / "anchors.parquet")
        if anchors.duplicated(IDENTITY).any() or not anchors.eligible.isin([True, False]).all():
            raise ValueError("Invalid reference anchors")
        inputs = ["run.json", "anchors.parquet"]
        if "sampling" in spec:
            plan = pd.read_parquet(root / "sampling_plan.parquet")
            pd.testing.assert_frame_equal(plan, anchors, check_dtype=False)
            if digest(plan.to_json()) != spec["sampling"]["plan_digest"]:
                raise ValueError("Saved sampling plan changed")
            inputs.append("sampling_plan.parquet")
        catalog = None
        if backend["name"] == "cp_measure":
            catalog = (
                pd.read_parquet(root / "feature_catalog.parquet")
                .sort_values("feature_index")
                .reset_index(drop=True)
            )
            pd.testing.assert_frame_equal(
                catalog, pd.DataFrame(backend["feature_catalog"]), check_dtype=False
            )
            if catalog.feature_name.tolist() != backend["feature_names"] or not np.array_equal(
                catalog.feature_index, np.arange(len(catalog))
            ):
                raise ValueError("CP feature order differs from extraction")
            inputs.append("feature_catalog.parquet")
        hashes.update({name: hash_input(root / name) for name in inputs})

    manifest = _read_manifest(root, spec, collections, anchors, hashes, stamps, hash_input)
    images = [
        col.images.loc[col.images.role.eq("intensity")].set_index(["fov_id", "channel"])
        for col in collections
    ]
    mask_ids = collections[0].fovs.set_index("fov_id").mask_set_id
    return ProfileRun(
        root,
        spec,
        labels,
        collections,
        images,
        mask_ids,
        metadata,
        manifest,
        anchors,
        catalog,
        hashes,
        stamps,
    )


def _read_manifest(root, spec, collections, anchors, hashes, stamps, hash_input):
    """Validate each committed shard against its sampling plan once per FOV."""
    sources, ids = spec["sources"], spec["fov_ids"]
    manifest = pd.read_parquet(root / "manifest.parquet").set_index(
        ["fov_id", "source_id"], verify_integrity=True
    )
    expected = pd.MultiIndex.from_product([ids, [s["source_id"] for s in sources]])
    if set(manifest.index) != set(expected) or manifest.feature_uri.duplicated().any():
        raise ValueError("Manifest must cover each FOV and source once")
    fields = ["feature_uri", "fingerprint", "n_rows", "n_nuclei", "n_eligible"]
    hashes["manifest"] = digest(manifest[fields].sort_index().reset_index().to_json())
    groups = anchors.groupby("fov_id", sort=False).indices
    verified = byte_count = 0
    with stage(f"report:{root.name}", f"Verifying {len(manifest):,} feature shards") as update:
        for fid in ids:
            name = f"anchors/{fid}.parquet"
            path = inside(root / "anchors", f"{fid}.parquet")
            local = pd.read_parquet(path)
            pd.testing.assert_frame_equal(
                local, anchors.iloc[groups.get(fid, [])].reset_index(drop=True), check_dtype=False
            )
            hashes[name] = hash_input(path)
            anchor_json = local.to_json()
            for source, col in zip(sources, collections):
                sid = source["source_id"]
                record = manifest.loc[(fid, sid)]
                path = inside(root, record.feature_uri)
                if not path.is_relative_to(root / "shards"):
                    raise ValueError("Expected a feature shard")
                commit = path.parent / "complete.json"
                stamps[commit] = _stamp(commit)
                done = json.loads(commit.read_text())
                if (
                    any(done[key] != record[key] for key in fields)
                    or done["source_id"] != sid
                    or done["fov_id"] != fid
                ):
                    raise ValueError("Shard commit differs from manifest")
                if (
                    record.fingerprint
                    != digest([spec["profile_run_id"], col.spec["items"][fid], anchor_json])
                    or record.n_nuclei != len(local)
                    or record.n_eligible != local.eligible.sum()
                ):
                    raise ValueError("Shard does not match reference anchors")
                hashes[record.feature_uri] = hash_input(path)
                verified += 1
                byte_count += stamps[path][1]
                update(
                    f"{verified:,}/{len(manifest):,} shards | {byte_count / 2**30:.2f} GiB verified"
                )
    return manifest


def feature_blocks(run):
    """Map each ordered channel context to the applicable feature-vector columns."""
    channels = run.spec["channels"]
    names = run.spec["profiler"]["feature_names"]
    contexts = [(), *((c,) for c in channels), *combinations(channels, 2)]
    blocks, features = {}, []
    for context in contexts:
        scope = SCOPES[len(context)]
        if run.catalog is None:
            indices = np.arange(len(names)) if len(context) == 1 else []
        else:
            indices = run.catalog.loc[run.catalog.scope.eq(scope), "feature_index"].to_numpy()
        if len(indices):
            blocks[context] = indices
            if context:  # Fixed-mask geometry is measured, but excluded from the preview.
                features.extend(
                    {"name": json.dumps([*context, names[i]]), "scope": scope} for i in indices
                )
    return blocks, pd.DataFrame(features, columns=["name", "scope"])


def objects(anchors, compartment):
    column = "matched_cell_id" if compartment == "cells" else "object_id"
    return (
        anchors[["fov_id", column]]
        .rename(columns={column: "object_id"})
        .dropna()
        .drop_duplicates()
        .sort_values(IDENTITY)
        .reset_index(drop=True)
    )


def read_shard(run, source, fid, compartments, blocks, images):
    sid = source["source_id"]
    record = run.manifest.loc[(fid, sid)]
    shard = pq.read_table(run.root / record.feature_uri)
    vectors = shard.column("features")
    table = shard.drop(["features"]).to_pandas()
    table["feature_row"] = np.arange(len(table))
    table["context"] = table.channels.map(tuple)
    if (
        len(table) != record.n_rows
        or table.duplicated(["compartment", "object_id", "context"]).any()
    ):
        raise ValueError("Incorrect row count or duplicate object/channel in shard")
    if set(table.compartment) - set(compartments) or set(table.context) - blocks.keys():
        raise ValueError("Unexpected compartment/channel context")
    expected = {key: source[key] for key in ("source_id", "dataset_id", "variant_id")}
    expected.update(
        profile_run_id=run.spec["profile_run_id"],
        feature_set_id=run.spec["feature_set_id"],
        fov_id=fid,
        mask_set_id=run.mask_ids.loc[fid],
    )
    for key, value in expected.items():
        if table[key].isna().any() or not table[key].eq(value).all():
            raise ValueError(f"Shard {key} differs from extraction")
    for channels, group in table.groupby("context", sort=False):
        registry = images.loc[list(channels)]
        for field in ("image_id", "reference_image_id"):
            ids = registry[field].tolist()
            if any(list(values) != ids for values in group[field + "s"]):
                raise ValueError(f"Incorrect {field} for channel context {channels}")
            valid = group[field].eq(ids[0]) if len(ids) == 1 else group[field].isna()
            if not valid.all():
                raise ValueError(f"Incorrect scalar {field} in shard")
        valid = group.channel.eq(channels[0]) if len(channels) == 1 else group.channel.isna()
        if not valid.all():
            raise ValueError("Incorrect scalar channel in shard")
    return table, vectors


def channel_matrix(table, vectors, eligible, chosen, compartment, blocks, dimension, cp):
    """Join channel blocks by object identity, preserving the selected row order."""
    expected = objects(eligible, compartment).object_id
    groups = dict(
        tuple(table.loc[table.compartment.eq(compartment)].groupby("context", sort=False))
    )
    columns = []
    for context, indices in blocks.items():
        group = groups.get(context, table.iloc[:0]).set_index("object_id")
        if set(group.index) != set(expected):
            raise ValueError("Missing or extra paired object/channel observation")
        if cp:
            if group.crop_id.notna().any():
                raise ValueError("Unexpected crop ID for full-object CP measurements")
        elif not group.crop_id.equals(eligible.set_index("object_id").crop_id.reindex(group.index)):
            raise ValueError("Unmatched MorphEm crop")
        if not context or chosen.empty:
            continue
        positions = group.loc[chosen.object_id, "feature_row"].to_numpy()
        values = np.stack(vectors.take(positions).to_numpy(zero_copy_only=False))
        if values.shape != (len(chosen), dimension):
            raise ValueError("Invalid feature-vector shape")
        if cp:
            outside = np.ones(dimension, dtype=bool)
            outside[indices] = False
            if not np.isnan(values[:, outside]).all():
                raise ValueError("CP value outside its feature scope")
        elif not np.isfinite(values).all():
            raise ValueError("Nonfinite MorphEm features")
        columns.append(values[:, indices])
    return np.column_stack(columns) if columns else np.empty((len(chosen), 0))


def preview_matrices(run, selected):
    """Read each preview FOV/source once. Rows are source-major in each compartment."""
    blocks, features = feature_blocks(run)
    comps = run.compartments
    chosen = {c: objects(selected, c) for c in comps}
    frames = {c: [] for c in comps}
    arrays = {c: np.empty((len(chosen[c]) * len(run.sources), len(features))) for c in comps}
    dimension = len(run.spec["profiler"]["feature_names"])
    fovs = selected.fov_id.unique()
    eligible_by_fov = run.anchors.loc[run.anchors.eligible].groupby("fov_id", sort=False)
    chosen_by_fov = {c: frame.groupby("fov_id", sort=False) for c, frame in chosen.items()}
    total = len(fovs) * len(run.sources)
    count = 0
    with stage(
        f"report:{run.root.name}",
        f"Assembling {len(selected):,} nuclei from {len(fovs):,} preview FOVs",
    ) as update:
        for si, source in enumerate(run.sources):
            for comp in comps:
                rows = chosen[comp].join(run.metadata, on="fov_id")
                frames[comp].append(
                    rows.assign(
                        compartment=comp,
                        reference_row=rows.index,
                        source_id=source["source_id"],
                        source_label=source["label"],
                    )
                )
            for fid in fovs:
                eligible = eligible_by_fov.get_group(fid)
                table, vectors = read_shard(
                    run, source, fid, comps, blocks, run.images[si].loc[fid]
                )
                for comp in comps:
                    subset = chosen[comp].iloc[chosen_by_fov[comp].indices.get(fid, [])]
                    if len(subset):
                        matrix = channel_matrix(
                            table,
                            vectors,
                            eligible,
                            subset,
                            comp,
                            blocks,
                            dimension,
                            run.catalog is not None,
                        )
                        arrays[comp][si * len(chosen[comp]) + subset.index] = matrix
                count += 1
                update(f"{count:,}/{total:,} preview shards assembled")
    return {c: pd.concat(frames[c], ignore_index=True) for c in comps}, arrays, features
