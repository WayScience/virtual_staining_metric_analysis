"""Data split and exportation parquet writing utilities to conform to Hugging Face data format"""

import hashlib
import json
from itertools import islice
from math import ceil
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from utils.fov_ingestion.collection import MicroscopyCollection
from utils.fov_ingestion.ingest import token
from utils.pedcp_data_integration.artifacts import Artifacts
from utils.pedcp_data_integration.recipe import TRAIN_CELL_LINE, TRAIN_TIME_POINTS

from .features import CHANNELS, FEATURES, GRID, MASKS, SIZE, tiles

ROW_BYTES = SIZE**2 * 26 + 2048
SHARD = (256 * 1024**2) // ROW_BYTES
GROUP = (32 * 1024**2) // ROW_BYTES


def split_wells(frame, density):
    """Determine the validation well for the given seeding density."""

    wells = sorted(set(zip(frame.plate.map(token), frame.well.map(token))))
    if len(wells) < 2:
        raise ValueError("Training requires at least two distinct (plate, well) pairs")
    columns = ["cell_line", "seeding_density"]
    group = [TRAIN_CELL_LINE, str(density)]

    def rank(well):
        key = json.dumps([42, list(zip(columns, group)), well])
        return hashlib.sha256(key.encode()).digest()

    plate, well = min(wells, key=rank)
    population = json.dumps([[p, w, group] for p, w in wells])
    return {
        "method": "one-well-per-group-sha256-v1",
        "group_by": columns,
        "seed": 42,
        "well_identity": ["plate", "well"],
        "population_fingerprint": hashlib.sha256(population.encode()).hexdigest(),
        "validation_wells": [{"plate": plate, "well": well}],
    }


def _manifest(collection, splitting):
    """Produce the manifest dictionary for the given collection and splitting."""
    return {
        "format": "pedcp-huggingface-parquet-v2",
        "source": str(collection.root),
        "source_fingerprint": collection.fingerprint,
        "dataset_id": collection.spec["dataset_id"],
        "crop_size": SIZE,
        "stride": None,
        "limit": None,
        "channels": list(CHANNELS),
        "features": FEATURES.to_dict(),
        "masks": MASKS,
        "image_encoding": "float32 TIFF (Pillow mode F), embedded bytes",
        "mask_encoding": "uint8 PNG, embedded bytes",
        "compression": "zstd",
        "shard_size_mb": 256,
        "rows_per_shard": SHARD,
        "row_group_size": GROUP,
        "image_dtype": "float32",
        "mask_dtype": "uint8",
        "mask_values": [0, 1],
        "intensity": "source values cast to float32; no additional normalization",
        "normalization_divisor": 65535.0,
        "splitting": splitting,
        "sampling": {
            "method": "uniform-per-fov-v1",
            "keep_fraction": 1.0,
            "seed": 42,
            "rounding": "nearest, minimum one crop",
        },
    }


def _shards(collection: MicroscopyCollection, splits: dict, spec: dict, root: Path, *, write: bool):
    """
    Write single FOV as Parquet shard and validate completed reruns.

    :param collection: The microscopy collection to export.
    :param splits: A dictionary mapping split names to DataFrames of FOVs.
    :param spec: The export specification dictionary.
    :param root: The root directory for output Parquet files.
    :param write: Whether to actually write the Parquet files.
    """
    # Compute the fingerprint for the current export specification.
    fingerprint = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
    schema = FEATURES.arrow_schema
    paths = set()

    # Iterate over each split and generate Parquet shards.
    for split, frame in splits.items():
        rows = tiles(collection, frame)
        count = len(frame) * len(GRID)
        for i, start in enumerate(range(0, count, SHARD)):
            path = root / f"{split}-{i:05d}-of-{ceil(count / SHARD):05d}.parquet"
            paths.add(path)
            identity = f"{fingerprint}:{len(paths)}".encode()
            expected = schema.with_metadata({**schema.metadata, b"train_export": identity})
            stop = min(start + SHARD, count)
            if write:
                with pq.ParquetWriter(path, expected, compression="zstd") as writer:
                    offset = start
                    while offset < stop:
                        size = min(GROUP, stop - offset, len(GRID) - offset % len(GRID))
                        batch = list(islice(rows, size))
                        writer.write_table(pa.Table.from_pylist(batch, schema=expected))
                        offset += size
            with pq.ParquetFile(path) as shard:
                if shard.metadata.num_rows != stop - start or not shard.schema_arrow.equals(
                    expected, check_metadata=True
                ):
                    raise ValueError(f"Invalid export shard: {path}")
    if set(root.glob("*.parquet")) != paths:
        raise ValueError(f"Unexpected export shards in {root}")


def export_density(source: Artifacts, output: Path):
    """Export the density-specific training data to the specified output directory.

    :param source: The source dataset containing collection and density information.
    :param output: The output directory where the exported data will be stored.
    """
    collection = MicroscopyCollection(source.collection)
    frame = collection.metadata().sort_values("fov_id")  # consistent ordering of FOVs

    # Ensure that the relevant columns are numeric for consistency.
    for key in ("site", "time_point", "seeding_density"):
        frame[key] = pd.to_numeric(frame[key], errors="raise")

    # Validate the metadata for the training dataset.
    required = ["site", "cell_line", "time_point", "seeding_density", "dataset_id"]
    if (
        collection.spec["dataset_id"] != source.dataset_id
        or frame[required].isna().any().any()
        or not frame.dataset_id.eq(source.dataset_id).all()
        or not frame.cell_line.eq(TRAIN_CELL_LINE).all()
        or not frame.seeding_density.eq(source.density).all()
        or not frame.time_point.isin(TRAIN_TIME_POINTS).all()
        or not frame.site.mod(1).eq(0).all()
        or not frame.site.between(0, 2**31 - 1).all()
    ):
        raise ValueError(f"Invalid training metadata for {source.dataset_id}")

    # Generate the payload for writing the export shards.
    # This includes finalizing data split, generating manifest and preparing the export directory structure.
    frame["site"] = frame.site.astype("int32")
    splitting = split_wells(frame, source.density)
    held = splitting["validation_wells"][0]
    validation = frame.plate.map(token).eq(held["plate"]) & frame.well.map(token).eq(held["well"])
    splits = {"train": frame.loc[~validation], "validation": frame.loc[validation]}
    spec = _manifest(collection, splitting)
    dest = Path(output).expanduser().resolve() / str(source.density)
    if dest.is_relative_to(collection.root):
        raise ValueError("Output must be outside the source collection")
    if dest.exists():
        if (
            not (dest / "_SUCCESS").is_file()
            or json.loads((dest / "export.json").read_text()) != spec
        ):
            raise ValueError(f"Incompatible export at {dest}; choose another output root")
        _shards(collection, splits, spec, dest / "data", write=False)
        print(f"Verified {dest}", flush=True)
        return
    dest.parent.mkdir(parents=True, exist_ok=True)

    # Export the training data to a temporary staging directory before moving it to the final destination.
    with TemporaryDirectory(dir=dest.parent, prefix=f".{source.density}-") as staging:
        stage = Path(staging)
        (stage / "data").mkdir()
        (stage / "export.json").write_text(json.dumps(spec, indent=2) + "\n")
        _shards(collection, splits, spec, stage / "data", write=True)
        (stage / "_SUCCESS").write_text(f"{len(frame) * len(GRID)} tiles\n")
        stage.rename(dest)
    print(f"Exported {dest}", flush=True)
