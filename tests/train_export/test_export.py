"""Regression checks for the full-grid, single-density export contract."""

import json
from itertools import product
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
from datasets import Dataset

from utils.pedcp_data_integration.artifacts import Artifacts
from utils.train_export import export
from utils.train_export.features import CHANNELS


def test_density_1000_split():
    # Physical wells from Assay_Plate1, checked against the original export.json.
    frame = pd.DataFrame(
        product(("BR00143976", "BR00143978", "BR00143980"), ("M13", "M14", "N13", "N14")),
        columns=["plate", "well"],
    )
    spec = export.split_wells(frame, 1000)
    assert (
        spec["population_fingerprint"]
        == "2bde174d568b4af8a3dfd9f244366e8d3623fd2efb06dcfaa0fb1ea698789b8b"
    )
    assert spec["validation_wells"] == [{"plate": "BR00143976", "well": "N13"}]
    assert export.split_wells(pd.concat([frame[::-1], frame.head()]), 1000) == spec
    with pytest.raises(ValueError, match="two distinct"):
        export.split_wells(frame.iloc[[0, 0]], 1000)


def test_export(tmp_path, monkeypatch):
    source = Artifacts(SimpleNamespace(metadata_root=tmp_path, large_output_root=tmp_path), 1000)
    frame = pd.DataFrame(
        [
            {
                "dataset_id": source.dataset_id,
                "fov_id": f"{well}_{site}",
                "plate": "BR00143976",
                "well": well,
                "site": site,
                "cell_line": "U2-OS",
                "seeding_density": "1000",
                "time_point": 24,
            }
            for well, site in product(["N13", "M13"], ["2", "1"])
        ]
    )
    pixels = np.zeros((1080, 1080), dtype=np.float32)
    pixels[0, :2] = -0.25, 65536.5
    planes = {("intensity", name): pixels for name in CHANNELS}
    planes["labels", "cells"] = (pixels > 0).astype(np.uint16) * 300
    planes["labels", "nuclei"] = (pixels < 0).astype(np.uint16) * 200
    reads = []

    def read(fov_id, *, normalize):
        assert normalize is False
        reads.append(fov_id)
        return planes.copy()

    collection = SimpleNamespace(
        root=source.collection,
        spec={"dataset_id": source.dataset_id},
        fingerprint="fixture",
        metadata=lambda: frame,
        read_fov=read,
    )
    monkeypatch.setattr(export, "MicroscopyCollection", lambda path: collection)
    export.export_density(source, tmp_path)
    dest = tmp_path / "1000"
    spec = json.loads((dest / "export.json").read_text())
    assert (dest / "_SUCCESS").read_text() == "100 tiles\n"
    assert spec["sampling"]["keep_fraction"] == 1
    assert (spec["rows_per_shard"], spec["row_group_size"]) == (157, 19)
    for split, well in (("train", "M13"), ("validation", "N13")):
        path = dest / "data" / f"{split}-00000-of-00001.parquet"
        table = pq.read_table(path)
        assert table["tile_id"].to_pylist() == [
            f"{well}_{i}:{k}" for i in (1, 2) for k in range(25)
        ]
        assert table["tile_x"].to_pylist()[:5] == [0, 206, 412, 618, 824]
        assert table["tile_y"][-1].as_py() == 824
        assert not table["all_fluorescence_nonconstant"][-1].as_py()
        first = Dataset(table)[0]
        assert first["all_fluorescence_nonconstant"]
        np.testing.assert_array_equal(np.asarray(first["IllumDNA"]), pixels[:256, :256])
        assert np.asarray(first["mask"])[0, :2].tolist() == [0, 1]
        assert np.asarray(first["nuclei_mask"])[0, :2].tolist() == [1, 0]

    export.export_density(source, tmp_path)
    assert sorted(reads) == sorted(frame.fov_id)
    frame.loc[0, "cell_line"] = "PA1"
    with pytest.raises(ValueError, match="training metadata"):
        export.export_density(source, tmp_path)
