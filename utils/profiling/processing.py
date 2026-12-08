"""Reference-based profile QC and preprocessing for CP and Morphem."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import recipe


def _reference_stats(values):
    """Median-impute nonfinite reference values before computing mean and std."""
    values = np.array(values, dtype=np.float64, copy=True)
    values[~np.isfinite(values)] = np.nan
    available = np.isfinite(values).any(axis=0)
    median = np.full(values.shape[1], np.nan)
    median[available] = np.nanmedian(values[:, available], axis=0)
    values = np.where(np.isnan(values), median, values)
    with np.errstate(over="ignore", invalid="ignore"):
        mean, std = values.mean(axis=0), values.std(axis=0)
    return median, mean, std, values


def _filter_reference(ref, columns, features, relative_std, suffix=""):
    """Record reference statistics and remove invalid or near-constant features."""
    median, mean, std, filled = _reference_stats(ref)
    features.loc[columns, ["median", "mean", "std"]] = np.column_stack((median, mean, std))
    finite = np.isfinite(median) & np.isfinite(mean) & np.isfinite(std)
    variable = std > relative_std * np.maximum(np.abs(mean), 1)
    features.loc[columns[~finite], "drop_reason"] = "nonfinite_reference_statistics" + suffix
    features.loc[columns[finite & ~variable], "drop_reason"] = (
        "near_zero_reference_variance" + suffix
    )
    return finite & variable, (median, mean, std), filled


def _prune_correlated(values, columns, missing, features, names, limit):
    """Greedily prune correlation, preferring less missing then earlier features."""
    priority = np.argsort(missing[columns], kind="stable")
    keep = np.ones(len(columns), dtype=bool)
    with threadpool_limits(limits=4):
        unit = values / np.linalg.norm(values, axis=0)
        for position, j in enumerate(priority):
            if not keep[j]:
                continue
            # One correlation vector at a time, never a dense feature-by-feature matrix.
            correlation = unit.T @ unit[:, j]
            later = priority[position + 1 :]
            redundant = later[keep[later] & (np.abs(correlation[later]) >= limit)]
            keep[redundant] = False
            features.loc[columns[redundant], "drop_reason"] = "correlated"
            features.loc[columns[redundant], "correlated_with"] = names[columns[j]]
    return keep


def _batches(n, size):
    """Yield bounded row slices shared by the missingness, transform and audit passes."""
    for start in range(0, n, size):
        yield slice(start, min(start + size, n))


def _source_stats(matrix, rows, records, count, batch_size, cp):
    """Audit the saved float32 profiles, not their float64 intermediates."""
    for source, record in enumerate(records):
        norms = np.empty(count, dtype=np.float64)
        finite_rows = finite_values = extreme = outliers = 0
        for batch in _batches(count, batch_size):
            start, stop = source * count + batch.start, source * count + batch.stop
            block = np.asarray(matrix[start:stop])
            finite = np.isfinite(block)
            finite_rows += int(finite.all(axis=1).sum())
            finite_values += int(finite.sum())
            norms[batch] = np.linalg.norm(block.astype(np.float64), axis=1)
            if cp:
                mask = np.abs(block) > 10
                extreme += int(mask.sum())
                outliers += int(mask.any(axis=1).sum())
                rows.loc[start : stop - 1, "outlier_abs_gt10"] = mask.any(axis=1)
        total = count * matrix.shape[1]
        record.update(
            finite_count=finite_rows, finite_value_count=finite_values, total_value_count=total
        )
        percentiles = [0, 50, 95, 99, 100]
        record.update(
            zip((f"norm_p{p}" for p in percentiles), np.percentile(norms, percentiles).tolist())
        )
        if cp:
            record.update(fraction_abs_gt10=extreme / total, outlier_count=outliers)
        if finite_rows != count:
            raise ValueError("Nonfinite values in saved float32 profiles")


def process_profiles(matrix, rows, n_ref, names, backend, folder):
    """QC source-major paired profiles and save the retained rows and features.

    CP uses reference median imputation, z-scoring and correlation pruning.
    Morphem retains raw values and drops features constant across all sources.
    Returns (clean_rows, clean_matrix, kept_names, summary), or None if skipped.
    """
    folder = Path(folder)
    names = list(names)
    n, d = matrix.shape
    if backend not in {"cp", "morphem"}:
        raise ValueError(f"Unknown profiling backend: {backend}")
    if len(rows) != n or len(names) != d or n_ref < 0 or (n and not n_ref):
        raise ValueError("Profile dimensions, metadata, or reference count disagree")
    if n_ref and (n_ref > n or n % n_ref):
        raise ValueError("Expected complete source-major pairs")
    sources = n // n_ref if n_ref else 0
    if not np.array_equal(rows.is_reference.to_numpy(), np.arange(n) < n_ref):
        raise ValueError("Expected reference rows first, followed by nonreference sources")
    for source in range(1, sources):
        keys = ["fov_id", "object_id"]
        left = rows.iloc[:n_ref][keys].reset_index(drop=True)
        right = rows.iloc[source * n_ref : (source + 1) * n_ref][keys].reset_index(drop=True)
        if not left.equals(right):
            raise ValueError("Object identities/order differ between sources")

    cp = backend == "cp"
    feature_limit, object_limit = recipe.MAX_FEATURE_MISSING, recipe.MAX_OBJECT_MISSING
    correlation_limit, relative_std = recipe.MAX_CORRELATION, recipe.MIN_RELATIVE_STD
    # Bound temporary batches by element count as well as row count.
    batch_size = max(1, min(8192, 1_000_000 // max(d, 1)))
    ref = np.asarray(matrix[:n_ref], dtype=np.float64)
    missing = (~np.isfinite(ref)).mean(axis=0) if n_ref else np.full(d, np.nan)
    features = pd.DataFrame(
        {
            "name": names,
            "original_index": np.arange(d),
            "reference_missing_fraction": missing,
            "median": np.nan,
            "mean": np.nan,
            "std": np.nan,
            "retained": False,
            "drop_reason": [None] * d,
            "correlated_with": [None] * d,
        }
    )
    objects = rows.iloc[:n_ref].copy().reset_index(drop=True)
    objects["max_missing_fraction"] = np.nan
    objects["retained"] = False
    source_qc = []

    for source in range(sources):
        record = {
            key: rows.iloc[source * n_ref][key] for key in ("source_id", "source") if key in rows
        }
        record.update(
            source_index=source,
            is_reference=source == 0,
            input_count=n_ref,
            retained_count=0,
            finite_count=None,
            finite_value_count=None,
            total_value_count=None,
            norm_p0=None,
            norm_p50=None,
            norm_p95=None,
            norm_p99=None,
            norm_p100=None,
            fraction_abs_gt10=None,
            outlier_count=None,
        )
        source_qc.append(record)

    summary = {
        "backend": backend,
        "input_rows": n,
        "input_objects": n_ref,
        "input_features": d,
        "preprocessing": {
            "max_feature_missing": feature_limit if cp else None,
            "max_object_missing": object_limit if cp else 0.0,
            "max_correlation": correlation_limit if cp else None,
            "min_relative_std": relative_std if cp else None,
            "feature_missing_basis": "original_reference",
            "object_missing_basis": "filtered_features_before_correlation"
            if cp
            else "all_features",
            "paired_exclusion": "any_source",
            "nonfinite_is_missing": True,
            "statistics_basis": "surviving_reference",
            "std_ddof": 0,
            "imputation": "surviving_reference_median" if cp else "none",
            "scaling": "surviving_reference_zscore" if cp else "none",
            "constant_basis": "reference_relative_std" if cp else "surviving_all_sources_exact",
            "correlation_priority": "original_reference_missing_then_original_index"
            if cp
            else None,
            "outliers": "flag_only_abs_gt10" if cp else "none",
        },
    }

    def audit(status, reason=None):
        count = int(objects.retained.sum())
        summary.update(
            status=status,
            retained_objects=count,
            retained_rows=count * sources,
            retained_features=int(features.retained.sum()),
        )
        if reason:
            summary["reason"] = reason
            pending = ~features.retained & features.drop_reason.isna()
            features.loc[pending, "drop_reason"] = f"group_skipped:{reason}"
        for record in source_qc:
            record["retained_count"] = count
        for name, table in (
            ("feature", features),
            ("object", objects),
            ("source", pd.DataFrame(source_qc)),
        ):
            table.to_parquet(folder / f"{name}_qc.parquet", index=False)
        (folder / "qc.json").write_text(json.dumps(summary, indent=2, allow_nan=False))

    if not n_ref or not d:
        return audit("skipped", "no_pairs" if not n_ref else "no_features")

    # First filter reference features, then exclude an object if any source fails QC.
    columns = np.arange(d)
    if cp:
        features.loc[missing > feature_limit, "drop_reason"] = "reference_missingness"
        columns = columns[missing <= feature_limit]

        if n_ref < 2:
            return audit("skipped", "too_few_reference_rows")

        if len(columns):
            valid = _filter_reference(ref[:, columns], columns, features, relative_std)[0]
            columns = columns[valid]

    if not len(columns):
        return audit("skipped", "no_features")

    row_missing = np.empty(n, dtype=np.float64)
    for batch in _batches(n, batch_size):
        row_missing[batch] = (~np.isfinite(np.asarray(matrix[batch])[:, columns])).mean(axis=1)
    max_missing = row_missing.reshape(sources, n_ref).max(axis=0)

    paired = max_missing <= (object_limit if cp else 0)
    objects["max_missing_fraction"] = max_missing
    objects["retained"] = paired
    count = int(paired.sum())
    if not count or (cp and count < 2):
        return audit("skipped", "no_pairs" if not count else "too_few_reference_rows")
    retained_rows = np.tile(paired, sources)

    # Refit CP statistics on surviving reference objects; Morphem stays unscaled.
    if cp:
        valid, (median, mean, std), filled = _filter_reference(
            ref[paired][:, columns], columns, features, relative_std, "_after_pairing"
        )
        columns, median, mean, std = columns[valid], median[valid], mean[valid], std[valid]
        keep = _prune_correlated(
            (filled[:, valid] - mean) / std, columns, missing, features, names, correlation_limit
        )
        columns, median, mean, std = columns[keep], median[keep], mean[keep], std[keep]
        del filled
    else:
        # A dimension constant only in reference may still encode a degradation response.
        low, high = np.full(d, np.inf), np.full(d, -np.inf)
        for batch in _batches(n, batch_size):
            block = np.asarray(matrix[batch])[retained_rows[batch]]
            if len(block):
                low, high = np.minimum(low, block.min(axis=0)), np.maximum(high, block.max(axis=0))
        with np.errstate(over="ignore", invalid="ignore"):
            features["mean"] = ref[paired].mean(axis=0)
            features["std"] = ref[paired].std(axis=0)
        features.loc[low == high, "drop_reason"] = "constant_all_sources"
        columns = columns[low != high]
    if not len(columns):
        return audit("skipped", "no_features")

    features.loc[columns, "retained"] = True
    clean_rows = rows.loc[retained_rows].copy().reset_index(drop=True)
    clean_rows["missing_fraction"] = row_missing[retained_rows]
    if cp:
        clean_rows["outlier_abs_gt10"] = False
    clean_matrix = np.lib.format.open_memmap(
        folder / "profiles.npy",
        mode="w+",
        dtype=np.float32,
        shape=(len(clean_rows), len(columns)),
    )

    offset = 0
    for batch in _batches(n, batch_size):
        block = np.asarray(matrix[batch])[retained_rows[batch]][:, columns].astype(np.float64)
        if cp:
            block = (np.where(np.isfinite(block), block, median) - mean) / std
        if not np.isfinite(block).all() or np.any(np.abs(block) > np.finfo(np.float32).max):
            raise ValueError("Profile transform is nonfinite or overflows float32")
        clean_matrix[offset : offset + len(block)] = block
        offset += len(block)
    clean_matrix.flush()
    _source_stats(clean_matrix, clean_rows, source_qc, count, batch_size, cp)
    kept_names = [names[j] for j in columns]
    clean_rows.to_parquet(folder / "profiles.parquet", index=False)
    (folder / "features.json").write_text(json.dumps(kept_names, indent=2))
    audit("ok")
    return clean_rows, clean_matrix, kept_names, summary
