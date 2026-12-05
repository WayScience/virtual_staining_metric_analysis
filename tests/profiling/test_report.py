"""Small scientific regressions for bounded paired profile previews."""

import importlib

import numpy as np
import pandas as pd
import pytest
from sklearn.decomposition import PCA

from utils.fov_ingestion.writer import digest
from utils.profiling.report import clean_cp, fit_pca95, report, select_preview
from utils.profiling.writer import atomic_json, feature_schema

from . import test_profiling_pilot as fixture_module

collections = fixture_module.collections
module = importlib.import_module("utils.profiling.report")


def test_preview_global_budget_rare_strata_fov_balance_and_order():
    anchors = pd.DataFrame(
        {
            "cell_line": ["abundant"] * 20 + ["rare"] * 2,
            "seeding_density": 1000,
            "plate": "P",
            "fov_id": ["F0", "F1"] * 11,
            "object_id": [str(i) for i in range(22)],
        }
    )
    chosen = select_preview(anchors, 7)
    assert chosen.groupby("cell_line").size().to_dict() == {"abundant": 5, "rare": 2}
    assert chosen.groupby(["cell_line", "fov_id"]).size().max() == 3
    pd.testing.assert_frame_equal(chosen, select_preview(anchors.sample(frac=1, random_state=7), 7))
    with pytest.raises(ValueError, match="increase"):
        select_preview(anchors, 1)


def _clean(reference, variant, scopes=None):
    n, d = reference.shape
    rows = pd.DataFrame(
        {
            "source_id": ["ref"] * n + ["prediction"] * n,
            "reference_row": list(range(n)) * 2,
            "object_id": [f"n{i}" for i in range(n)] * 2,
        }
    )
    features = pd.DataFrame(
        {"name": [f"f{i}" for i in range(d)], "scope": scopes or ["single_channel"] * d}
    )
    return clean_cp(np.concatenate([reference, variant]), rows, features, "ref")


def test_reference_only_imputation_scaling_no_variant_leakage():
    reference = np.column_stack(
        [
            np.ones(5),
            np.arange(5.0),
            np.arange(5.0) * 2,
            np.arange(5.0) * 3,
            np.arange(5.0) * 4,
            np.ones(5),
        ]
    )
    reference[1, 1] = np.nan  # Exactly 20%, one of four retained features (<30%).
    variant = reference.copy()
    variant[0, 1] = np.inf
    before = reference.copy()
    models = []
    for factor in [1, 1000]:
        rows, matrix, decisions, qc, model, reason = _clean(
            reference,
            variant * factor,
            ["geometry", *["single_channel"] * 5],
        )
        assert reason is None and len(rows) == 10 and np.isfinite(matrix).all()
        assert decisions.retained.tolist() == [False, True, True, True, True, False]
        assert not qc.pair_excluded.any()
        expected = reference[:, 1:5].copy()
        expected[1, 0] = 2.5
        np.testing.assert_allclose(matrix[:5], (expected - expected.mean(0)) / expected.std(0))
        np.testing.assert_allclose(model["reference_medians"], [2.5, 4, 6, 8])
        models.append(model)
    for name in models[0]:
        np.testing.assert_array_equal(models[0][name], models[1][name])
    np.testing.assert_array_equal(reference, before)


def test_any_source_failure_excludes_whole_pair_and_rechecks_variance():
    reference = np.array([[0, 1, 0], [1, 3, 0], [2, 5, 0], [100, 7, 9]], dtype=float)
    variant = reference + 1
    variant[-1, :2] = [np.nan, np.inf]
    rows, matrix, decisions, qc, model, reason = _clean(reference, variant)
    assert reason is None and rows.object_id.tolist() == ["n0", "n1", "n2"] * 2
    assert matrix.shape == (6, 2) and qc.pair_excluded.sum() == 2
    assert decisions.reason.iloc[-1] == "zero_reference_variance_after_pair_qc"
    np.testing.assert_allclose(model["mean"], [1, 3])
    np.testing.assert_allclose(model["reference_medians"], [1, 3])


def test_pca_matches_full_svd_without_scaling():
    x = np.random.default_rng(42).normal(size=(73, 9)) * np.arange(1, 10) + 1e4
    scores, model = fit_pca95(x)
    expected = PCA(n_components=0.95, svd_solver="full").fit(x)
    np.testing.assert_allclose(model["explained_variance"], expected.explained_variance_)
    np.testing.assert_allclose(model["mean"], expected.mean_)
    np.testing.assert_allclose(scores, (x - model["mean"]) @ model["components"].T)
    assert model["explained_variance_ratio"].sum() >= 0.95


def _small_run(root, backend="cp_measure"):
    """Migrated tiny on-disk catalogs/shards; no mock collection or pixel dependency."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    root.mkdir()
    fovs, channels, sources, collection_specs = ["f0", "f1"], ["ER", "DNA"], [], []
    for i in range(2):
        folder = root.parent / f"{root.name}-source{i}"
        folder.mkdir()
        spec = {"dataset_id": "tiny", "items": {fid: {} for fid in fovs}}
        if i:
            spec.update(
                {
                    "reference_fingerprint": sources[0]["fingerprint"],
                    "variant_id": "model-v2",
                    "kind": "prediction",
                    "label": "Model v2",
                    "transform": {"name": "virtual_stain", "mask_policy": "fixed_reference"},
                }
            )
        atomic_json(folder / "collection.json", spec)
        (folder / "_SUCCESS").write_text(digest(spec))
        pd.DataFrame(
            {
                "fov_id": fovs,
                "mask_set_id": "m",
                "metadata_json": "{}",
                "cell_line": ["A", "B"],
                "plate": "p",
                "seeding_density": 100,
            }
        ).to_parquet(folder / "fovs.parquet", index=False)
        pd.DataFrame(
            [
                {
                    "fov_id": fid,
                    "role": "intensity",
                    "channel": ch,
                    "image_id": f"{i}:{fid}:{ch}",
                    "reference_image_id": f"0:{fid}:{ch}",
                }
                for fid in fovs
                for ch in channels
            ]
        ).to_parquet(folder / "image_registry.parquet", index=False)
        sources.append(
            {
                "source_id": f"s{i}",
                "fingerprint": digest(spec),
                "dataset_id": "tiny",
                "variant_id": "model-v2" if i else "reference",
                "uri": str(folder),
            }
        )
        collection_specs.append(spec)
    catalog = pd.DataFrame(
        [
            {"feature_index": i, "feature_name": f"f{i}", "family": family, "scope": scope}
            for i, (family, scope) in enumerate(
                [
                    ("sizeshape", "geometry"),
                    ("intensity", "single_channel"),
                    ("intensity", "single_channel"),
                    ("pearson", "channel_pair"),
                ]
            )
        ]
    )
    description = {"name": backend, "feature_names": catalog.feature_name.tolist()}
    if backend == "cp_measure":
        description.update(
            {
                "feature_catalog": catalog.to_dict("records"),
                "settings": {"compartments": ["nuclei", "cells"]},
            }
        )
        catalog.to_parquet(root / "feature_catalog.parquet", index=False)
    spec = {
        "sources": sources,
        "fov_ids": fovs,
        "channels": channels,
        "reference_fingerprint": sources[0]["fingerprint"],
        "feature_set_id": "features",
        "profiler": description,
    }
    spec["profile_run_id"] = "profile_" + digest(spec)[:24]
    atomic_json(root / "run.json", spec)
    (root / "_SUCCESS").write_text(digest(spec))
    anchors = pd.DataFrame(
        {
            "fov_id": ["f0", "f0", "f0", "f1"],
            "object_id": ["n0", "n1", "n2", "n3"],
            "compartment": "nuclei",
            "crop_id": [f"crop{i}" for i in range(4)],
            "matched_cell_id": ["c0", "c0", "c1", None],
            "eligible": True,
        }
    )
    anchors.to_parquet(root / "anchors.parquet", index=False)
    (root / "anchors").mkdir()
    for fid, local in anchors.groupby("fov_id"):
        local.reset_index(drop=True).to_parquet(root / "anchors" / f"{fid}.parquet", index=False)
    records = []
    for si, source in enumerate(sources):
        for fid in fovs:
            local = anchors.loc[anchors.fov_id.eq(fid)].reset_index(drop=True)
            observations = []
            objects = {"nuclei": local.object_id.tolist()}
            contexts = [[c] for c in channels]
            if backend == "cp_measure":
                objects["cells"] = local.matched_cell_id.dropna().unique().tolist()
                contexts = [[], *contexts, channels]
            for comp, ids in objects.items():
                for context in contexts:
                    for j, oid in enumerate(ids):
                        values = (
                            np.arange(4, dtype=float)
                            + j
                            + si * 0.1
                            + (10 if context == ["DNA"] else 0)
                        )
                        if backend == "cp_measure":
                            indices = {0: [0], 1: [1, 2], 2: [3]}[len(context)]
                            values[[k for k in range(4) if k not in indices]] = np.nan
                            if len(context) == 1:
                                values[2] = (
                                    np.nan
                                )  # Applicable missingness, not structural padding.
                        images, refs = (
                            [f"{si}:{fid}:{c}" for c in context],
                            [f"0:{fid}:{c}" for c in context],
                        )
                        observations.append(
                            {
                                "profile_run_id": spec["profile_run_id"],
                                "feature_set_id": "features",
                                "source_id": source["source_id"],
                                "dataset_id": "tiny",
                                "variant_id": source["variant_id"],
                                "fov_id": fid,
                                "mask_set_id": "m",
                                "object_id": oid,
                                "compartment": comp,
                                "crop_id": None
                                if backend == "cp_measure"
                                else local.set_index("object_id").loc[oid, "crop_id"],
                                "channels": context,
                                "channel": context[0] if len(context) == 1 else None,
                                "image_ids": images,
                                "reference_image_ids": refs,
                                "image_id": images[0] if len(context) == 1 else None,
                                "reference_image_id": refs[0] if len(context) == 1 else None,
                                "features": values.tolist(),
                            }
                        )
            folder = root / "shards" / f"s{si}-{fid}"
            folder.mkdir(parents=True)
            pq.write_table(
                pa.Table.from_pylist(observations, schema=feature_schema(4)),
                folder / "features.parquet",
            )
            record = {
                "fov_id": fid,
                "source_id": source["source_id"],
                "fingerprint": digest(
                    [spec["profile_run_id"], collection_specs[si]["items"][fid], local.to_json()]
                ),
                "feature_uri": f"shards/s{si}-{fid}/features.parquet",
                "n_rows": len(observations),
                "n_eligible": len(local),
                "n_nuclei": len(local),
            }
            atomic_json(folder / "complete.json", record)
            records.append(record)
    pd.DataFrame(records).to_parquet(root / "manifest.parquet", index=False)
    return root


def test_generic_sources_shared_cohort_scope_assembly_and_resume(tmp_path, monkeypatch):
    captured = {}

    def capture(values, rows, sources, folder, space, seed):
        captured[space] = (values.copy(), rows.copy())
        assert sources[1]["label"] == "virtual_stain: Model v2"
        rows.to_parquet(folder / "profiles.parquet", index=False)
        return {"status": "skipped", "reason": "test intercept"}

    monkeypatch.setattr(module, "_embed", capture)
    summaries = []
    for backend in ["morphem", "cp_measure"]:
        root = _small_run(tmp_path / backend, backend)
        success = (root / "_SUCCESS").read_bytes()
        summary = report(root, preview_limit=4)
        summaries.append(summary)
        assert summary == report(root, preview_limit=4)
        assert (root / "_SUCCESS").read_bytes() == success
        assert not (root / "report" / ".report.lock").exists()
        with pytest.raises(ValueError, match="incompatible"):
            report(root, preview_limit=3)
        # A failed report may be rebuilt without touching completed extraction.
        (root / "report" / "_SUCCESS").unlink()
        assert report(root, preview_limit=4) == summary
    assert summaries[0]["selection_hash"] == summaries[1]["selection_hash"]
    assert captured["cp_cells"][1].object_id.tolist() == ["c0", "c1"] * 2
    assert captured["cp_nuclei"][0].shape == (8, 3)  # 2 intensity + 1 pair; no geometry/padding.
    raw = captured["morphem_joint"][0]
    np.testing.assert_allclose(raw[0], [0, 1, 2, 3, 10, 11, 12, 13])  # Stored ER, DNA order.
    decisions = pd.read_csv(
        tmp_path / "cp_measure" / "report" / "cp_nuclei" / "feature_decisions.csv"
    )
    assert decisions.reference_missing_rate.tolist() == [0, 1, 0, 1, 0]


@pytest.mark.parametrize(
    "corruption,match",
    [
        ("reference_image_ids", "Image provenance"),
        ("object_id", "paired object"),
        ("features", "outside catalog scope"),
        ("profile_run_id", "provenance"),
    ],
)
def test_reject_bad_shards_without_extraction_changes(tmp_path, corruption, match):
    root = _small_run(tmp_path / "run")
    path = root / "shards/s1-f0/features.parquet"
    table = pd.read_parquet(path)
    index = 3  # First single-channel observation (three geometry rows precede it).
    if corruption == "features":
        vector = table.at[index, "features"].copy()
        vector[0] = 123
        table.at[index, "features"] = vector
    elif corruption == "reference_image_ids":
        table[corruption] = [
            ["wrong"] if i == index else list(value) for i, value in enumerate(table[corruption])
        ]
    else:
        table.at[index, corruption] = "wrong"
    table.to_parquet(path, index=False)
    with pytest.raises(ValueError, match=match):
        report(root)
    assert (root / "_SUCCESS").exists()
    assert not (root / "report/_SUCCESS").exists()


def test_tiny_constant_and_real_umap_headless_smoke(tmp_path):
    rng = np.random.default_rng(42)
    reference = rng.normal(size=(8, 5))
    values = np.concatenate([reference, reference + 0.2])
    rows = pd.DataFrame(
        {
            "reference_row": list(range(8)) * 2,
            "source_id": ["ref"] * 8 + ["model"] * 8,
            "cell_line": ["A", "B"] * 8,
            "seeding_density": 100,
        }
    )
    sources = [
        {"source_id": "ref", "label": "Reference"},
        {"source_id": "model", "label": "Prediction"},
    ]
    for name, x, frame, match in [
        ("tiny", values[:2], rows.iloc[:2], "too few"),
        ("constant", np.ones_like(values), rows, "zero total"),
    ]:
        folder = tmp_path / name
        folder.mkdir()
        result = module._embed(x, frame, sources, folder, name, 42)
        assert result["status"] == "skipped" and match in result["reason"]
        assert not (folder / "coordinates.parquet").exists()
    folder = tmp_path / "real"
    folder.mkdir()
    result = module._embed(values, rows, sources, folder, "morphem_joint", 42)
    assert result["status"] == "complete"
    coordinates = pd.read_parquet(folder / "coordinates.parquet")
    assert len(coordinates) == 16 and np.isfinite(coordinates[["UMAP1", "UMAP2"]]).all().all()
    assert (folder / "preview_1.png").read_bytes().startswith(b"\x89PNG")


def test_completed_report_rejects_artifact_changes(tmp_path, monkeypatch):
    root = _small_run(tmp_path / "run")
    monkeypatch.setattr(module, "_embed", lambda *a: {"status": "skipped", "reason": "test"})
    report(root)
    (root / "report/selection_coverage.csv").write_text("changed")
    with pytest.raises(ValueError, match="output hashes"):
        report(root)


@pytest.mark.parametrize("prediction", [False, True])
def test_real_cp_extraction_saved_cohort_and_tiny_report(tmp_path, collections, prediction):
    from utils.profiling.cp_measure import CPMeasureProfiler
    from utils.profiling.crops import CropPolicy
    from utils.profiling.runner import profile_collections
    from utils.profiling.sampling import SamplingPolicy

    reference, variant = collections
    if prediction:
        # Exercise the collection contract, not a future prediction exporter:
        # same stored planes/reference links, no degradation transform required.
        from utils.fov_ingestion.collection import MicroscopyCollection

        spec = dict(variant.spec)
        spec.pop("transform")
        spec.pop("variant_id")
        spec.update(kind="prediction", mask_policy="fixed_reference", label="Model preview")
        atomic_json(variant.root / "collection.json", spec)
        (variant.root / "_SUCCESS").write_text(digest(spec))
        variant = MicroscopyCollection(variant.root)
    root = tmp_path / "real_cp"
    profile_collections(
        reference,
        [variant],
        root,
        CPMeasureProfiler(families=["intensity"]),
        crop_policy=CropPolicy(16),
        sampling_policy=SamplingPolicy(1),
    )
    summary = report(root)
    assert summary["n_selected_nuclei"] == 1
    assert set(summary["spaces"]) == {"cp_nuclei", "cp_cells"}
    assert all(value["status"] == "skipped" for value in summary["spaces"].values())
    if prediction:
        import json

        saved = json.loads((root / "run.json").read_text())
        assert saved["sources"][1]["variant_id"] == "source_" + variant.fingerprint[:24]
        variant.spec["mask_policy"] = "predicted_masks"
        with pytest.raises(ValueError, match="fixed-reference-mask"):
            profile_collections(
                reference,
                [variant],
                tmp_path / "invalid_prediction",
                CPMeasureProfiler(families=["intensity"]),
                dry_run=True,
            )
        variant.spec["mask_policy"] = "fixed_reference"
    profile_collections(
        reference,
        [variant],
        root,
        CPMeasureProfiler(families=["intensity"]),
        crop_policy=CropPolicy(16),
        sampling_policy=SamplingPolicy(1),
    )
    assert report(root) == summary  # Resume-only manifest flags do not invalidate the report.
