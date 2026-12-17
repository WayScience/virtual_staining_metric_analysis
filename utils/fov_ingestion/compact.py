"""Pack completed full-FOV collections to reduce file count."""

import argparse
import fcntl
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from utils.fov_ingestion.collection import MicroscopyCollection
from utils.fov_ingestion.writer import PACKED

PIXELS = "pixels.ome-arrow"
MARKER = "_ome_arrow_dataset.json"
SIDECARS = ("objects.parquet", "relationships.parquet")
REGISTRY = "image_registry.parquet"


def _check_tree(folder, names):
    """Check that a folder contains exactly the expected files and no symlinks."""
    # Never recursively remove a user's additional files or follow a directory link.
    if folder.is_symlink() or {p.name for p in folder.iterdir()} != set(names):
        raise ValueError(f"Unexpected loose collection contents: {folder}")
    if any(p.is_symlink() for p in folder.iterdir()):
        raise ValueError(f"Unexpected link in {folder}")


def _check_catalogs(root, ids):
    """Verify that the loose FOV-level Parquet files match the root-level catalogs."""
    for local, catalog in [("fov.parquet", "fovs.parquet"), (REGISTRY, REGISTRY)]:
        merged = pq.ParquetFile(root / catalog).read()
        offset = 0
        for fid in ids:
            table = pq.ParquetFile(root / "fovs" / fid / local).read().cast(merged.schema)
            if not merged.slice(offset, len(table)).equals(table):
                raise ValueError(f"Loose {local} differs from {catalog}: {fid}")
            offset += len(table)
        if offset != len(merged):
            raise ValueError(f"Unexpected rows in {catalog}")


def _index(chunks, schema, group):
    """Add physical indexing columns to a chunk table for a given row group."""
    # The installed OME reader looks up payloads by chunk_id within a row group.
    # IDs may restart at zero for each image: never mix images in one row group.
    n = chunks.num_rows
    physical = {
        "row_group_id": [group] * n,
        "row_index_in_group": range(n),
        "fragment_path": ["chunks.parquet"] * n,
    }
    return pa.Table.from_arrays(
        [
            pa.array(physical[f.name], type=f.type) if f.name in physical else chunks[f.name]
            for f in schema
        ],
        schema=schema,
    )


def _write_checked(path, table):
    """Write a Parquet table to disk and verify the round trip."""
    pq.write_table(table, path, compression="zstd")
    if not pq.ParquetFile(path).read().equals(table, check_metadata=True):
        raise ValueError(f"Parquet round trip failed: {path}")


def _pack_shard(collection: MicroscopyCollection, ids: list[str], dest: Path):
    """Pack loose FOV-level OME-Arrow shards into a single destination shard.

    :param collection: The source collection containing loose FOVs.
    :param ids: The FOV identifiers to pack.
    :param dest: The destination folder for the packed shard.
    """
    loose = collection.root / "fovs"
    pixels = dest / PIXELS
    pixels.mkdir()
    sample = loose / ids[0] / PIXELS
    schema = pq.read_schema(sample / "chunks.parquet")
    index_schema = pq.read_schema(sample / "index.parquet")
    marker = json.loads((sample / MARKER).read_text())
    images, indices, records = [], [], {}
    with pq.ParquetWriter(pixels / "chunks.parquet", schema, compression="zstd") as writer:
        # Iterate over each FOV to pack its chunks into the destination shard.
        for fid in ids:
            folder = loose / fid
            src = folder / PIXELS

            # Ensure the necessary files and directories exist for the current FOV.
            _check_tree(
                folder,
                [PIXELS, "complete.json", "provenance.json", REGISTRY, "fov.parquet", *SIDECARS],
            )
            _check_tree(src, [MARKER, "images.parquet", "chunks.parquet", "index.parquet"])
            done = json.loads((folder / "complete.json").read_text())
            if done["fov_id"] != fid or done["fingerprint"] != collection.spec["items"][fid]:
                raise ValueError(f"Loose completion mismatch: {fid}")
            # Record the completion and provenance information for the current FOV.
            records[fid] = {
                "completion": done,
                "provenance": json.loads((folder / "provenance.json").read_text()),
            }

            # Read the metadata for the current FOV.
            current = json.loads((src / MARKER).read_text())
            if (
                current["layout"] != "typed-chunk-dataset"
                or current["version"] != marker["version"]
            ):
                raise ValueError(f"Unsupported OME-Arrow layout: {src}")
            image = pq.ParquetFile(src / "images.parquet").read()
            rows = collection.images.iloc[collection._image_rows[fid]]
            local = rows.ome_arrow_uri.eq(f"fovs/{fid}/{PIXELS}")
            expected = set(rows.loc[local, "image_id"])
            image_ids = image["image_id"].to_pylist()
            # Verify that the expected image IDs match the actual image IDs in the current FOV.
            if (
                not expected
                or set(image_ids) != expected
                or len(image_ids) != len(expected)
                or not rows.loc[~local, "role"].eq("labels").all()
                or (not local.all() and "reference_collection_uri" not in collection.spec)
            ):
                raise ValueError(f"Local registry mismatch: {fid}")
            images.append(image)

            # Read the chunks (subdivisions of image data) for the current FOV.
            chunks = pq.ParquetFile(src / "chunks.parquet").read()
            if (
                set(chunks["image_id"].to_pylist()) != expected
                or current["chunk_count"] != chunks.num_rows
                or current["image_count"] != len(expected)
            ):
                raise ValueError(f"Chunk catalog mismatch: {fid}")
            for image_id in image_ids:
                plane = chunks.filter(pc.equal(chunks["image_id"], image_id))
                if pc.count_distinct(plane["chunk_id"]).as_py() != plane.num_rows:
                    raise ValueError(f"Duplicate chunk: {image_id}")
                indices.append(_index(plane, index_schema, len(indices)))
                writer.write_table(plane, row_group_size=plane.num_rows)

    # Write the consolidated images and index tables for all FOVs.
    _write_checked(pixels / "images.parquet", pa.concat_tables(images))
    index = pa.concat_tables(indices)
    _write_checked(pixels / "index.parquet", index)
    marker.update(image_count=len(indices), chunk_count=index.num_rows)
    (pixels / MARKER).write_text(json.dumps(marker, indent=2))
    for name in SIDECARS:
        tables = []
        for fid in ids:
            table = pq.ParquetFile(loose / fid / name).read()
            # Relationships have no fov_id, and an empty FOV is valid.
            tables.append(
                table.append_column("_packed_fov", pa.array([fid] * len(table), pa.string()))
            )
        _write_checked(dest / name, pa.concat_tables(tables, promote_options="permissive"))
    (dest / "records.json").write_text(json.dumps(records, allow_nan=False))
    if json.loads((dest / "records.json").read_text()) != records:
        raise ValueError(f"Provenance mismatch: {dest}")


def _verify_pixels(collection, ids, dest):
    """Compare every decoded image, exercising the actual rebuilt physical index."""
    from ome_arrow import OMEArrowDataset

    packed = OMEArrowDataset(dest / PIXELS)
    for fid in ids:
        source = OMEArrowDataset(collection.root / "fovs" / fid / PIXELS)
        for image_id in source.images["image_id"].to_pylist():
            before = source.read_image(image_id)
            after = packed.read_image(image_id)
            if (
                before.shape != after.shape
                or before.dtype != after.dtype
                or before.tobytes() != after.tobytes()
            ):
                raise ValueError(f"Pixel round trip failed: {image_id}")


def compact(root, *, remove_loose=False, fovs_per_shard=32):
    """Publish a packed registry last; failed attempts leave loose readers working."""
    if fovs_per_shard < 1:
        raise ValueError("fovs_per_shard must be positive")
    root = Path(root).resolve()
    with (root / ".ingest.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        collection = MicroscopyCollection(root)
        if collection.packed:
            return
        ids = sorted(collection.spec["items"])
        loose = root / "fovs"
        if not ids or set(collection._image_rows) != set(ids):
            raise ValueError("Image registry differs from collection")
        _check_tree(loose, ids)
        _check_catalogs(root, collection.spec["items"])
        locations = {}
        with TemporaryDirectory(dir=root, prefix=".packing-") as tmp:
            stage = Path(tmp)
            for start in range(0, len(ids), fovs_per_shard):
                group = ids[start : start + fovs_per_shard]
                name = f"shard-{start // fovs_per_shard:06d}"
                dest = stage / name
                dest.mkdir()
                _pack_shard(collection, group, dest)
                _verify_pixels(collection, group, dest)
                locations.update(dict.fromkeys(group, f"{PACKED}/{name}/{PIXELS}"))
                print(f"{root}: verified {len(locations)}/{len(ids)} FOVs", flush=True)

            registry = pq.ParquetFile(root / REGISTRY).read()
            uris = [
                locations[fid] if uri == f"fovs/{fid}/{PIXELS}" else uri
                for fid, uri in zip(collection.images.fov_id, collection.images.ome_arrow_uri)
            ]
            field = registry.schema.field("ome_arrow_uri")
            registry = registry.set_column(
                registry.schema.get_field_index(field.name), field, pa.array(uris, type=field.type)
            )
            registry = registry.replace_schema_metadata(
                {**(registry.schema.metadata or {}), b"storage_layout": PACKED.encode()}
            )
            _write_checked(stage / REGISTRY, registry)
            if MicroscopyCollection(root).fingerprint != collection.fingerprint:
                raise ValueError("Source changed during compaction")
            # Readers see either the original or the fully verified registry. Keep
            # collection.json and _SUCCESS byte-identical for existing descendants.
            stage.rename(root / PACKED)
            try:
                (root / PACKED / REGISTRY).replace(root / REGISTRY)
            except OSError:
                (root / PACKED).rename(stage)
                raise
        if remove_loose:
            shutil.rmtree(loose)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--remove-loose", action="store_true")
    args = parser.parse_args()
    for path in args.roots:
        compact(path, remove_loose=args.remove_loose)
