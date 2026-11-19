"""Focused reference-fit and paired-QC regressions for the CP disk contract."""

import json

import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import StandardScaler

from utils.fov_ingestion.writer import digest
from utils.profiling.cp_embedding import clean_cp_compartment, prepare_cp
from utils.profiling.writer import feature_schema


def test_plot_palettes_match_morphem_notebooks():
    import matplotlib as mpl

    from utils.profiling.cp_embedding_plots import _blur_palette, _palettes

    rows = pd.DataFrame({"cell_line": [f"line{i:02d}" for i in range(18)],
                         "plate": ["p2", "p1"] * 9,
                         "seeding_density": [8000, 1000, 2000, 4000, 12000, 1000] * 3})
    palettes = _palettes([rows.iloc[::-1], rows])
    for key in ["cell_line", "plate", "seeding_density"]:
        levels = sorted(rows[key].unique())
        cmap = mpl.colormaps["viridis" if key == "seeding_density" else "tab20"]
        start, stop = (0, 1) if key == "cell_line" else (0.1, 0.9)
        np.testing.assert_array_equal(list(palettes[key].values()),
                                      cmap(np.linspace(start, stop, len(levels))))
        assert list(palettes[key]) == list(map(str, levels))
    sources = pd.DataFrame({"source_id": ["high", "ref", "mid", "low"],
                            "blur": ["high", "reference", "mid", "low"],
                            "sigma_px": [6.2, 0, 4.4, 2.5]})
    assert _blur_palette(sources) == {"reference": "#34495e", "low": "#e3b354",
                                      "mid": "#df7852", "high": "#a53860"}


def _raw_folder(folder, reference, variant, scopes=None):
    folder.mkdir()
    n, d = reference.shape
    np.save(folder / "raw_applicable.npy", np.concatenate([reference, variant]))
    pd.DataFrame({
        "column_index": np.arange(d), "feature_index": np.arange(d),
        "name": [f"DNA|f{i}" for i in range(d)], "family": "intensity",
        "scope": scopes or ["single_channel"] * d, "context": "DNA",
    }).to_parquet(folder / "feature_catalog.parquet", index=False)
    frames = []
    sources = [{"source_id": "ref", "sigma_px": 0}, {"source_id": "blur", "sigma_px": 1}]
    for i, source in enumerate(sources):
        frames.append(pd.DataFrame({
            "row_index": i * n + np.arange(n), "reference_row": np.arange(n),
            "fov_id": "fov", "compartment": "nuclei",
            "object_id": [f"n{j}" for j in range(n)], **source,
            "cell_line": "A", "plate": "p", "well": "w", "seeding_density": 100,
        }))
    pd.concat(frames, ignore_index=True).to_parquet(folder / "raw_profiles.parquet", index=False)
    (folder / "analysis.json").write_text(json.dumps({"sources": sources}))
    return folder


def test_reference_only_imputation_scaling_and_no_variant_leakage(tmp_path):
    reference = np.array([[10, 0, 1, 7], [10, np.nan, 3, 7],
                          [10, 4, 5, 7], [10, 6, 7, 7]], dtype=float)
    variant = reference.copy()
    variant[:, 1:3] += 1000
    variant[0, 1] = np.inf
    scopes = ["geometry", "single_channel", "single_channel", "single_channel"]
    models = []
    for i, factor in enumerate([1, 100]):
        folder = _raw_folder(tmp_path / str(i), reference, variant * factor, scopes)
        before = (folder / "raw_applicable.npy").read_bytes()
        rows, matrix = clean_cp_compartment(folder, max_feature_missing=0.3, max_object_missing=0.5)
        assert (folder / "raw_applicable.npy").read_bytes() == before
        with np.load(folder / "preprocessing_model.npz") as saved:
            model = {k: saved[k].copy() for k in saved.files}
        models.append(model)
        expected = np.array([[0, 1], [4, 3], [4, 5], [6, 7]], dtype=float)
        scaler = StandardScaler().fit(expected)
        np.testing.assert_allclose(matrix[:4], scaler.transform(expected))
        np.testing.assert_allclose(model["reference_medians"], [4, 4])
        np.testing.assert_allclose(model["mean"], scaler.mean_)
        np.testing.assert_allclose(model["std"], scaler.scale_)
        assert model["feature_mask"].tolist() == [False, True, True, False]
        assert len(rows) == 8 and np.isfinite(matrix).all()
        assert rows.loc[4, "n_imputed"] == 1
        np.testing.assert_array_equal(rows.reference_row, list(range(4)) * 2)
        np.testing.assert_allclose(rows.l2.iloc[:4], 0)
        assert rows.l2.iloc[4:].gt(0).all()
        assert json.loads((folder / "analysis.json").read_text())["preprocessing"]["clip"] is False
        assert rows.n_abs_scaled_gt10.sum() > 0
    for name in ["reference_medians", "mean", "std", "feature_mask"]:
        np.testing.assert_array_equal(models[0][name], models[1][name])


def test_any_source_failure_excludes_pair_and_refits_post_qc(tmp_path):
    # f2 has reference variance only because of the object removed by variant QC.
    reference = np.array([[0, 1, 0], [1, 3, 0], [2, 5, 0], [100, 7, 9]], dtype=float)
    variant = reference + 1
    variant[-1, :2] = [np.nan, np.inf]
    folder = _raw_folder(tmp_path / "paired", reference, variant)
    rows, matrix = clean_cp_compartment(folder)
    assert rows.object_id.tolist() == ["n0", "n1", "n2"] * 2
    assert matrix.shape == (6, 2)
    np.testing.assert_array_equal(rows.row_index, np.arange(6))
    np.testing.assert_array_equal(rows.reference_row, [0, 1, 2] * 2)
    with np.load(folder / "preprocessing_model.npz") as model:
        np.testing.assert_allclose(model["mean"], [1, 3])
        np.testing.assert_allclose(model["reference_medians"], [1, 3])
        assert model["feature_mask"].tolist() == [True, True, False]
    exclusions = pd.read_csv(folder / "pair_exclusions.csv")
    assert len(exclusions) == 2 and set(exclusions.object_id) == {"n3"}
    assert set(exclusions.reason) == {"row_missingness", "paired_source_failed"}
    decisions = pd.read_csv(folder / "feature_decisions.csv")
    assert decisions.reason.iloc[-1] == "zero_reference_variance_after_pair_qc"
    qc = pd.read_parquet(folder / "row_missingness.parquet")
    assert qc.n_missing.sum() == 1 and qc.n_inf.sum() == 1
    with pytest.raises(FileExistsError, match="already exist"):
        clean_cp_compartment(folder)


def test_missing_source_observation_is_not_imputed(tmp_path):
    reference = np.array([[0, 1], [2, 3], [4, 5]], dtype=float)
    folder = _raw_folder(tmp_path / "absent", reference, reference + 1)
    rows = pd.read_parquet(folder / "raw_profiles.parquet")
    rows.loc[5, "object_id"] = "not_in_reference"
    rows.to_parquet(folder / "raw_profiles.parquet", index=False)
    with pytest.raises(ValueError, match="incorrectly paired"):
        clean_cp_compartment(folder)


def _small_run(root):
    """Two tiny actual collections/shards, including a stratum with no cells."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    root.mkdir()
    fovs = ["f0", "f1"]
    channels = ["DNA", "ER"]
    sources = []
    for i in range(2):
        collection = root / f"source{i}"
        collection.mkdir()
        spec = {"dataset_id": "tiny", "items": {fid: {} for fid in fovs}}
        if i:
            spec.update({"reference_fingerprint": sources[0]["fingerprint"],
                         "variant_id": "blur", "transform": {"name": "gaussian_blur",
                         "mask_policy": "fixed_reference", "parameters": {"sigma_px": 1}}})
        (collection / "collection.json").write_text(json.dumps(spec))
        (collection / "_SUCCESS").write_text(digest(spec))
        pd.DataFrame({"fov_id": fovs, "mask_set_id": "m", "metadata_json": "{}",
                      "cell_line": ["A", "B"], "plate": "p", "well": ["w0", "w1"],
                      "seeding_density": 100}).to_parquet(collection / "fovs.parquet", index=False)
        pd.DataFrame([{"fov_id": fid, "role": "intensity", "channel": ch,
                       "image_id": f"{i}:{fid}:{ch}", "reference_image_id": f"0:{fid}:{ch}"}
                      for fid in fovs for ch in channels]).to_parquet(
                          collection / "image_registry.parquet", index=False)
        sources.append({"source_id": f"s{i}", "fingerprint": digest(spec), "dataset_id": "tiny",
                        "variant_id": "blur" if i else "reference", "uri": f"source{i}"})
    catalog = pd.DataFrame([
        {"feature_index": i, "feature_name": f"f{i}", "family": family, "scope": scope}
        for i, (family, scope) in enumerate([
            ("sizeshape", "geometry"), ("intensity", "single_channel"),
            ("intensity", "single_channel"), ("pearson", "channel_pair")])
    ])
    spec = {"sources": sources, "fov_ids": fovs, "channels": channels,
            "reference_fingerprint": sources[0]["fingerprint"], "profile_run_id": "run",
            "feature_set_id": "features", "profiler": {"name": "cp_measure",
            "feature_names": catalog.feature_name.tolist(),
            "feature_catalog": catalog.to_dict("records"),
            "settings": {"compartments": ["nuclei", "cells"]}}}
    (root / "run.json").write_text(json.dumps(spec))
    (root / "_SUCCESS").write_text(digest(spec))
    catalog.to_parquet(root / "feature_catalog.parquet", index=False)
    pd.DataFrame({"fov_id": ["f0", "f0", "f1", "f1"],
                  "object_id": ["n0", "n1", "n2", "unused"],
                  "matched_cell_id": ["c0", "c0", None, None],
                  "eligible": [True, True, True, False]}).to_parquet(
                      root / "anchors.parquet", index=False)
    records = []
    for source in sources:
        sid = source["source_id"]
        for fid in fovs:
            observations = []
            objects = {"nuclei": ["n0", "n1"] if fid == "f0" else ["n2"],
                       "cells": ["c0"] if fid == "f0" else []}
            for comp, ids in objects.items():
                for context in [[], ["DNA"], ["ER"], ["DNA", "ER"]]:
                    for j, oid in enumerate(ids):
                        values = np.full(4, np.nan)
                        indices = {0: [0], 1: [1, 2], 2: [3]}[len(context)]
                        values[indices] = j + 1
                        if len(context) == 1:
                            values[2] = np.nan  # Applicable missingness, unlike structural NaNs.
                        images = [f"{sid[1:]}:{fid}:{ch}" for ch in context]
                        refs = [f"0:{fid}:{ch}" for ch in context]
                        observations.append({"profile_run_id": "run", "feature_set_id": "features",
                            "source_id": sid, "dataset_id": "tiny", "variant_id": source["variant_id"],
                            "fov_id": fid, "mask_set_id": "m", "object_id": oid, "compartment": comp,
                            "crop_id": None, "channels": context,
                            "channel": context[0] if len(context) == 1 else None,
                            "image_ids": images, "reference_image_ids": refs,
                            "image_id": images[0] if len(context) == 1 else None,
                            "reference_image_id": refs[0] if len(context) == 1 else None,
                            "features": values.tolist()})
            folder = root / "shards" / f"{sid}-{fid}"
            folder.mkdir(parents=True)
            pq.write_table(pa.Table.from_pylist(observations, schema=feature_schema(4)),
                           folder / "features.parquet")
            record = {"fov_id": fid, "source_id": sid, "fingerprint": f"{sid}-{fid}",
                      "feature_uri": f"shards/{sid}-{fid}/features.parquet",
                      "n_rows": len(observations), "n_eligible": len(objects["nuclei"]),
                      "n_nuclei": 2}
            (folder / "complete.json").write_text(json.dumps(record))
            records.append(record)
    pd.DataFrame(records).to_parquet(root / "manifest.parquet", index=False)
    (root / "warnings").mkdir()
    with (root / "warnings" / "s1-f0.jsonl").open("w") as stream:
        for attempt in ["failed", "completed"]:
            stream.write(json.dumps({"message": "undefined", "category": "RuntimeWarning",
                "filename": "cp.py", "lineno": 4, "source_id": "s1", "fov_id": "f0",
                "attempt_id": attempt, "count": 2, "profile_run_id": "run"}) + "\n")


def test_prepare_full_audit_sampled_pairs_and_scope_validation(tmp_path):
    root = tmp_path / "run"
    _small_run(root)
    output = root / "analysis_embedding"
    _, sources, reports = prepare_cp(root, output, cells_per_stratum=1)
    assert len(sources) == 2 and reports["warnings"]["emissions"] == 4
    audit = pd.read_csv(output / "feature_missingness.csv")
    assert audit.n_values.sum() == 48  # 4 full-data objects x 6 values x 2 sources.
    assert audit.n_missing.sum() == 16  # Not the sampled cohort, not structural NaNs.
    assert audit.n_inf.sum() == 0
    structural = pd.read_csv(output / "structural_diagnostics.csv")
    assert structural.n_structural.sum() > 0 and structural.n_not_nan.sum() == 0
    coverage = reports["sampling"]
    assert coverage.loc[coverage.compartment.eq("cells") & coverage.cell_line.eq("B"), "empty"].all()
    folder = output / "compartments" / "nuclei"
    raw = np.load(folder / "raw_applicable.npy")
    assert raw.shape == (4, 6)
    rows = pd.read_parquet(folder / "raw_profiles.parquet")
    assert set(rows.object_id) <= {"n0", "n1", "n2"}
    assert len(set(rows.loc[rows.source_id.eq("s0"), "object_id"]) & {"n0", "n1"}) == 1
    np.testing.assert_array_equal(rows.reference_row, [0, 1, 0, 1])
    np.testing.assert_allclose(raw[:2], raw[2:], equal_nan=True)
    assert pd.read_csv(output / "warning_summary.csv").attempt_id.nunique() == 2
    # Corrupt only a structural position; emit diagnostics and fail, never silently ignore it.
    import pyarrow.parquet as pq

    path = root / "shards" / "s0-f0" / "features.parquet"
    table = pq.read_table(path).to_pandas()
    vector = table.at[0, "features"].copy()
    vector[1] = 123
    table.at[0, "features"] = vector
    table.to_parquet(path, index=False)
    with pytest.raises(ValueError, match="outside catalog scope"):
        prepare_cp(root, root / "invalid_analysis", cells_per_stratum=1)
    assert not (root / "invalid_analysis" / "_PREPARED").exists()
