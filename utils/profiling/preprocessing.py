"""Fit CP preprocessing on references and PCA on the joint feature matrix."""

import numpy as np

from . import recipe


def _observed_variance(values):
    # All-missing columns have zero usable variance.
    variance = np.zeros(values.shape[1])
    observed = np.isfinite(values).any(axis=0)
    variance[observed] = np.nanvar(values[:, observed], axis=0)
    return variance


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
    variance = _observed_variance(reference)
    keep = (missing <= recipe.MAX_FEATURE_MISSING) & (variance > 0) & np.isfinite(variance)
    keep &= ~features.scope.eq("geometry").to_numpy()
    decisions["reference_missing_rate"] = missing
    decisions["reference_variance"] = variance
    decisions["retained_before_pair_qc"] = keep
    decisions["retained"] = False
    decisions["reason"] = np.select(
        [features.scope.eq("geometry"), missing > recipe.MAX_FEATURE_MISSING, variance <= 0],
        ["geometry_excluded", "reference_missingness", "zero_reference_variance"],
        default="retained",
    )
    if not keep.any():
        return rows.iloc[:0], values[:0, :0], decisions, qc, {}, "no reference-variable features"
    columns = np.flatnonzero(keep)
    qc["nonfinite_fraction"] = np.isnan(values[:, columns]).mean(axis=1)
    qc["fails_object_qc"] = qc.nonfinite_fraction.gt(recipe.MAX_OBJECT_MISSING)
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
    post_variance = _observed_variance(reference)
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
        pca = PCA(n_components=recipe.PCA_VARIANCE, svd_solver="full").fit(values)
        scores = pca.transform(values)
    return scores, {
        "mean": pca.mean_,
        "components": pca.components_,
        "explained_variance": pca.explained_variance_,
        "explained_variance_ratio": pca.explained_variance_ratio_,
    }
