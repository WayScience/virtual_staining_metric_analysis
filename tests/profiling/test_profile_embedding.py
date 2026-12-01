"""Focused numerical and paired-landmark checks for the embedding notebook."""

import json

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from utils.profiling.embedding import distances, embed_umap, fit_pca95, stratified_anchors


def test_stratified_anchors_covers_rare_types_and_is_order_independent():
    anchors = pd.DataFrame({
        "cell_line": ["abundant"] * 20 + ["rare"] * 2,
        "seeding_density": 1000, "plate": "P", "fov_id": "F",
        "object_id": [str(i) for i in range(22)], "compartment": "nuclei",
        "crop_id": [str(i) for i in range(22)],
    })
    selected = stratified_anchors(anchors, 5)
    assert selected.groupby("cell_line").size().to_dict() == {"abundant": 5, "rare": 2}
    assert not selected.object_id.duplicated().any()
    shuffled = stratified_anchors(anchors.sample(frac=1, random_state=7), 5)
    pd.testing.assert_frame_equal(selected.reset_index(drop=True), shuffled.reset_index(drop=True))


def test_streamed_pca_matches_full_svd(tmp_path):
    rng = np.random.default_rng(42)
    x = rng.normal(size=(73, 9)) * np.arange(1, 10) + 1e4
    scores, spectrum = fit_pca95(x, tmp_path, batch_size=11, threads=1)
    expected = PCA(n_components=0.95, svd_solver="full").fit(x)
    k = expected.n_components_
    assert scores.shape == (len(x), k)
    assert spectrum.cumulative_variance.iloc[k - 1] >= 0.95
    assert spectrum.cumulative_variance.iloc[k - 2] < 0.95
    with np.load(tmp_path / "pca_model.npz") as saved:
        np.testing.assert_allclose(saved["mean"], expected.mean_)
        np.testing.assert_allclose(saved["explained_variance"], expected.explained_variance_)
        # Compare projection operators; eigenvector signs are arbitrary.
        components = saved["components"]
        np.testing.assert_allclose(
            components.T @ components, expected.components_.T @ expected.components_, atol=1e-10
        )
        np.testing.assert_allclose(scores, (x - saved["mean"]) @ components.T, atol=2e-6)


def test_distances_preserve_zero_norm_missingness():
    a = np.array([[0, 0], [1, 0], [1, 0], [1, 0]])
    b = np.array([[1, 0], [0, 1], [1, 0], [0, 0]])
    l2, relative, cosine = distances(a, b)
    np.testing.assert_allclose(l2, [1, np.sqrt(2), 0, 1])
    np.testing.assert_allclose(relative, [np.nan, np.sqrt(2), 0, 1], equal_nan=True)
    np.testing.assert_allclose(cosine, [np.nan, 1, 0, np.nan], equal_nan=True)


def test_landmark_umap_keeps_matched_sources_and_projects_every_row(tmp_path):
    rng = np.random.default_rng(42)
    reference = rng.normal(size=(40, 6))
    x = np.concatenate([reference, reference + 0.2])
    rows = pd.DataFrame({
        "row_index": np.arange(80), "reference_row": np.tile(np.arange(40), 2),
        "sigma_px": np.repeat([0, 1], 40), "cell_line": np.tile(["A", "B"], 40),
        "plate": "P", "seeding_density": 1000,
    })
    (tmp_path / "analysis.json").write_text(json.dumps({"n_profiles": 80}))
    scores, _ = fit_pca95(x, tmp_path, threads=1)
    result = embed_umap(
        scores, rows, tmp_path, mode="landmark", landmark_cells=12, n_neighbors=5,
        batch_size=17,
    )
    assert len(result) == 80
    assert result.is_umap_fit.sum() == 24
    assert result.groupby("reference_row").is_umap_fit.nunique().eq(1).all()
    assert np.isfinite(result[["UMAP1", "UMAP2", "pca_l2"]]).all().all()
    assert result.loc[result.sigma_px.eq(0), "pca_l2"].eq(0).all()
    assert (tmp_path / "_SUCCESS").is_file()
