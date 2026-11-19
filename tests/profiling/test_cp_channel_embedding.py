"""Small channel mapping, frozen preprocessing and recomputed-diagnostic regressions."""

import numpy as np
import pandas as pd
import pytest

from utils.fov_ingestion.writer import digest
from utils.profiling.cp_channel_embedding import (
    _channel_columns,
    _channel_rows,
    _direct_low_high,
    _marked,
    _validate_child,
)


def test_channel_columns_follow_preprocessing_order_not_catalog_order():
    catalog = pd.DataFrame({
        "column_index": [4, 0, 3, 1, 2],
        "scope": ["single_channel", "geometry", "channel_pair", "single_channel", "single_channel"],
        "context": ["DNA", "DNA", "DNA", "ER", "DNA"],
        "name": ["DNA|b", "shape", "colocalization", "ER|a", "DNA|a"],
    })
    positions, selected = _channel_columns(catalog, np.array([3, 4, 1, 2]), "DNA")
    assert positions.tolist() == [1, 3]
    assert selected.parent_column_index.tolist() == [4, 2]
    assert selected.name.tolist() == ["DNA|b", "DNA|a"]
    assert selected.column_index.tolist() == [0, 1]
    assert selected.scope.eq("single_channel").all()
    with pytest.raises(ValueError, match="No retained"):
        _channel_columns(catalog, np.array([3, 1]), "DNA")


def test_channel_metrics_raw_row_mapping_and_frozen_scaling():
    # Parent kept raw rows 1 and 3; dropped rows and another channel must not count.
    raw = np.array([[999., 999., 999.], [2., np.nan, 99.],
                    [999., 999., 999.], [np.inf, 8., np.nan]])
    raw_before = raw.copy()
    medians, mean, std = np.array([4., 6.]), np.array([1., 2.]), np.array([1., .5])
    imputed = np.where(np.isfinite(raw[[1, 3], :2]), raw[[1, 3], :2], medians)
    frozen = (imputed - mean) / std
    frozen_before = frozen.copy()
    rows = pd.DataFrame({"row_index": [0, 1], "raw_row_index": [1, 3],
                         "reference_row": [0, 0], "object_id": ["a", "a"],
                         "n_imputed": [999, 999], "n_abs_scaled_gt10": [999, 999],
                         "l2": [999., 999.], "pca_l2": [999., 999.],
                         "UMAP1": [999., 999.], "cosine_ER": [999., 999.]})
    catalog = pd.DataFrame({"parent_column_index": [0, 1], "name": ["DNA|a", "DNA|b"]})
    result, qc, features = _channel_rows(rows, frozen, raw, catalog, "DNA")
    assert result.n_imputed.tolist() == [1, 1]
    assert result.n_abs_scaled_gt10.tolist() == [0, 1]
    assert result.l2.tolist() == [0, np.sqrt(20)]
    assert result.relative_l2.iloc[1] == pytest.approx(np.sqrt(20 / 65))
    assert result.cosine_distance.iloc[1] == pytest.approx(1 - 99 / np.sqrt(65 * 153))
    assert qc.n_missing.tolist() == [1, 0] and qc.n_inf.tolist() == [0, 1]
    assert features.n_missing.tolist() == [0, 1]
    assert features.n_inf.tolist() == [1, 0]
    assert not {"pca_l2", "UMAP1", "cosine_ER"} & set(result)
    np.testing.assert_array_equal(result.raw_row_index, rows.raw_row_index)
    np.testing.assert_array_equal(frozen, frozen_before)
    np.testing.assert_array_equal(raw, raw_before)


def test_marker_rejects_changed_config_and_incomplete_output(tmp_path):
    import json

    config = {"parent_digest": "frozen"}
    (tmp_path / "analysis.json").write_text(json.dumps(config))
    with pytest.raises(FileNotFoundError):
        _marked(tmp_path)
    (tmp_path / "_SUCCESS").write_text(digest(config))
    assert _marked(tmp_path) == config
    (tmp_path / "analysis.json").write_text(json.dumps({"parent_digest": "changed"}))
    with pytest.raises(ValueError, match="marker/config mismatch"):
        _marked(tmp_path)


def test_reuse_rejects_request_and_artifact_mismatch(tmp_path):
    import json

    request = {"parent_digest": "frozen", "channel": "DNA"}
    config = {"channel_request": request, "channel_output_digests": {}}
    (tmp_path / "analysis.json").write_text(json.dumps(config))
    (tmp_path / "_SUCCESS").write_text(digest(config))
    with pytest.raises(ValueError, match="request mismatch"):
        _validate_child(tmp_path, {**request, "parent_digest": "changed"})
    with pytest.raises(ValueError, match="output digests mismatch"):
        _validate_child(tmp_path, request)


def test_direct_low_high_and_successive_steps_use_channel_vectors(tmp_path):
    from utils.profiling.cp_embedding_plots import _successive_steps

    x = np.array([[1., 0.], [0., 2.], [2., 2.], [3., 0.]])
    np.save(tmp_path / "joint_profiles.npy", x)
    np.save(tmp_path / "pca_scores.npy", x)
    rows = pd.DataFrame({
        "row_index": range(4), "raw_row_index": range(4), "reference_row": 0,
        "source_id": ["ref", "low", "mid", "high"], "sigma_px": range(4),
        "blur": ["ref", "low", "mid", "high"], "cell_line": "A", "plate": "p",
        "well": "w", "seeding_density": 100, "object_id": "o", "fov_id": "f",
    })
    catalog = pd.DataFrame({"parent_column_index": [0, 1], "name": ["DNA|a", "DNA|b"]})
    rows, _, _ = _channel_rows(rows, x, x, catalog, "DNA")
    rows["pca_l2"] = rows.l2
    rows[["UMAP1", "UMAP2"]] = x
    direct = _direct_low_high(rows, tmp_path)
    assert direct.from_row_index.tolist() == [1] and direct.to_row_index.tolist() == [3]
    assert direct.l2.iloc[0] == pytest.approx(np.sqrt(13))
    assert direct.cosine_distance.iloc[0] == pytest.approx(1)
    assert rows.cosine_distance.iloc[-1] == pytest.approx(0)  # Not reference→high.
    assert _successive_steps(rows, tmp_path, tmp_path, rows[["source_id"]]) == 3
    steps = pd.read_parquet(tmp_path / "all_successive_steps.parquet")
    np.testing.assert_allclose(steps.standardized_l2, [np.sqrt(5), 2, np.sqrt(5)])
    assert steps.from_n_imputed.eq(0).all()
