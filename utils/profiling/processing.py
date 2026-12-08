"""
Profile processing and reference-based feature numerical QC for morphem and cp_measure.
This is custom because this analysis involves jointly processing
    reference and degraded profiles and certain QC thresholds needed to be learned from
    the reference set and then applied to the degraded profiles.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import recipe


def _reference_stats(values):
    """
    Compute reference-based statistics

    :param values: 2D array of values with shape (n_samples, n_features)
    :return: tuple of (median, mean, std, values)
    """
    values = np.array(values, dtype=np.float64, copy=True)
    values[~np.isfinite(values)] = np.nan
    available = np.isfinite(values).any(axis=0)
    median = np.full(values.shape[1], np.nan)
    median[available] = np.nanmedian(values[:, available], axis=0)
    values = np.where(np.isnan(values), median, values)
    with np.errstate(over="ignore", invalid="ignore"):
        mean, std = values.mean(axis=0), values.std(axis=0)
    return median, mean, std, values


def process_profiles(matrix, rows, n_ref, names, backend, folder):
    """
    Process profiles with reference-based QC and optional embedding.

    :param matrix: 2D array of profile values with shape (n_samples, n_features)
    :param rows: DataFrame of row metadata
    :param n_ref: Number of reference rows at the start of the matrix
    :param names: List of feature names
    :param backend: Profiling backend, either "cp" or "morphem"
    :param folder: Directory to write output files
    :return: Tuple of (clean_rows, clean_matrix, n_ref, names) if embedding is performed, else None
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
        if (
            not rows.iloc[:n_ref][keys]
            .reset_index(drop=True)
            .equals(rows.iloc[source * n_ref : (source + 1) * n_ref][keys].reset_index(drop=True))
        ):
            raise ValueError("Object identities/order differ between sources")

    cp = backend == "cp"

    # CP measure specific QC thresholds
    feature_limit = recipe.MAX_FEATURE_MISSING
    object_limit = recipe.MAX_OBJECT_MISSING
    correlation_limit = recipe.MAX_CORRELATION
    relative_std = recipe.MIN_RELATIVE_STD

    # Drop highly missing features based on reference (undergraded features)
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

    # Per-source QC record initialization
    # 'source' is either the reference (profiled from raw images) or
    # degraded (profiled from degraded images)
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

    # Initialize the summary dictionary with backend and input information.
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

    # Internal helper to summarize what is being done during the QC process.
    def audit(status, reason=None):
        summary.update(
            status=status,
            retained_objects=int(objects.retained.sum()),
            retained_rows=int(objects.retained.sum()) * sources,
            retained_features=int(features.retained.sum()),
        )
        if reason:
            summary["reason"] = reason
            pending = ~features.retained & features.drop_reason.isna()
            features.loc[pending, "drop_reason"] = f"group_skipped:{reason}"
        for record in source_qc:
            record["retained_count"] = int(objects.retained.sum())
        features.to_parquet(folder / "feature_qc.parquet", index=False)
        objects.to_parquet(folder / "object_qc.parquet", index=False)
        pd.DataFrame(source_qc).to_parquet(folder / "source_qc.parquet", index=False)
        (folder / "qc.json").write_text(json.dumps(summary, indent=2, allow_nan=False))

    # Skip processing if there are no reference rows or no features.
    if not n_ref or not d:
        audit("skipped", "no_pairs" if not n_ref else "no_features")
        return None

    # Initialize the array of column indices for features.
    columns = np.arange(d)
    if cp:
        features.loc[missing > feature_limit, "drop_reason"] = "reference_missingness"
        columns = columns[missing <= feature_limit]

        # Skip if there are too few reference rows after filtering by missingness.
        if n_ref < 2:
            audit("skipped", "too_few_reference_rows")
            return None

        # Compute reference statistics for the remaining columns.
        if len(columns):
            median, mean, std, _ = _reference_stats(ref[:, columns])
            features.loc[columns, ["median", "mean", "std"]] = np.column_stack((median, mean, std))
            finite = np.isfinite(median) & np.isfinite(mean) & np.isfinite(std)
            variable = std > relative_std * np.maximum(np.abs(mean), 1)
            features.loc[columns[~finite], "drop_reason"] = "nonfinite_reference_statistics"
            features.loc[columns[finite & ~variable], "drop_reason"] = (
                "near_zero_reference_variance"
            )
            columns = columns[finite & variable]

    if not len(columns):
        audit("skipped", "no_features")
        return None

    # Compute per-row (object level) missingness
    row_missing = np.empty(n, dtype=np.float64)
    for start in range(0, n, batch_size):
        block = np.asarray(matrix[start : start + batch_size])[:, columns]
        row_missing[start : start + len(block)] = (~np.isfinite(block)).mean(axis=1)
    max_missing = row_missing.reshape(sources, n_ref).max(axis=0)

    # Determine which objects (rows) are retained based on their maximum missing fraction.
    paired = max_missing <= (object_limit if cp else 0)
    objects["max_missing_fraction"] = max_missing
    objects["retained"] = paired
    count = int(paired.sum())
    if not count or (cp and count < 2):
        audit("skipped", "no_pairs" if not count else "too_few_reference_rows")
        return None

    # Compute reference statistics after pairing objects.
    if cp:
        median, mean, std, filled = _reference_stats(ref[paired][:, columns])
        features.loc[columns, ["median", "mean", "std"]] = np.column_stack((median, mean, std))
        finite = np.isfinite(median) & np.isfinite(mean) & np.isfinite(std)
        variable = std > relative_std * np.maximum(np.abs(mean), 1)
        features.loc[columns[~finite], "drop_reason"] = (
            "nonfinite_reference_statistics_after_pairing"
        )
        features.loc[columns[finite & ~variable], "drop_reason"] = (
            "near_zero_reference_variance_after_pairing"
        )
        valid = finite & variable
        columns, median, mean, std = columns[valid], median[valid], mean[valid], std[valid]
        standardized = (filled[:, valid] - mean) / std
        # One correlation vector at a time: no feature-by-feature dense square allocation.
        priority = np.argsort(missing[columns], kind="stable")
        keep = np.ones(len(columns), dtype=bool)
        with threadpool_limits(limits=4):
            norms = np.linalg.norm(standardized, axis=0)
            unit = standardized / norms
            for position, j in enumerate(priority):
                if not keep[j]:
                    continue
                correlation = unit.T @ unit[:, j]
                correlation[j] = 1.0  # Explicit stable diagonal; never prune the representative.
                later = priority[position + 1 :]
                redundant = later[keep[later] & (np.abs(correlation[later]) >= correlation_limit)]
                keep[redundant] = False
                features.loc[columns[redundant], "drop_reason"] = "correlated"
                features.loc[columns[redundant], "correlated_with"] = names[columns[j]]
        columns, median, mean, std = columns[keep], median[keep], mean[keep], std[keep]
    else:
        # A dimension constant only in reference may still encode a degradation response.
        low, high = np.full(d, np.inf), np.full(d, -np.inf)
        for start in range(0, n, batch_size):
            stop = min(start + batch_size, n)
            block = np.asarray(matrix[start:stop])[paired[np.arange(start, stop) % n_ref]]
            if len(block):
                low, high = np.minimum(low, block.min(axis=0)), np.maximum(high, block.max(axis=0))
        with np.errstate(over="ignore", invalid="ignore"):
            features["mean"] = ref[paired].mean(axis=0)
            features["std"] = ref[paired].std(axis=0)
        features.loc[low == high, "drop_reason"] = "constant_all_sources"
        columns = columns[low != high]
    if not len(columns):
        audit("skipped", "no_features")
        return None

    # Mark the retained features and prepare the clean matrix and rows for further processing.
    features.loc[columns, "retained"] = True
    retained_rows = np.tile(paired, sources)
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

    # Fill the clean matrix with the retained data in batches.
    offset = 0
    for start in range(0, n, batch_size):
        stop = min(start + batch_size, n)
        block = np.asarray(matrix[start:stop])[retained_rows[start:stop]][:, columns].astype(
            np.float64
        )
        if cp:
            block = (np.where(np.isfinite(block), block, median) - mean) / std
        if not np.isfinite(block).all() or np.any(np.abs(block) > np.finfo(np.float32).max):
            raise ValueError("Profile transform is nonfinite or overflows float32")
        clean_matrix[offset : offset + len(block)] = block
        offset += len(block)
    clean_matrix.flush()

    # Compute norms and outlier statistics for each source in the clean matrix.
    for source, record in enumerate(source_qc):
        norms = np.empty(count, dtype=np.float64)
        # Initialize counters for finite rows, finite values, extreme values, and outliers.
        finite_rows = finite_values = extreme = outliers = 0
        for first in range(0, count, batch_size):
            start = source * count + first
            block = np.asarray(
                clean_matrix[start : source * count + min(first + batch_size, count)]
            )
            finite = np.isfinite(block)
            finite_rows += int(finite.all(axis=1).sum())
            finite_values += int(finite.sum())
            norms[first : first + len(block)] = np.linalg.norm(block.astype(np.float64), axis=1)
            if cp:
                mask = np.abs(block) > 10
                extreme += int(mask.sum())
                outliers += int(mask.any(axis=1).sum())
                clean_rows.loc[start : start + len(block) - 1, "outlier_abs_gt10"] = mask.any(
                    axis=1
                )
        record.update(
            finite_count=finite_rows,
            finite_value_count=finite_values,
            total_value_count=count * len(columns),
        )
        record.update(
            zip(
                ("norm_p0", "norm_p50", "norm_p95", "norm_p99", "norm_p100"),
                np.percentile(norms, [0, 50, 95, 99, 100]).tolist(),
            )
        )
        if cp:
            record.update(
                fraction_abs_gt10=extreme / (count * len(columns)), outlier_count=outliers
            )
        if finite_rows != count:
            raise ValueError("Nonfinite values in saved float32 profiles")

    # Save the cleaned rows and features for downstream analysis.
    kept_names = [names[j] for j in columns]
    clean_rows.to_parquet(folder / "profiles.parquet", index=False)
    (folder / "features.json").write_text(json.dumps(kept_names, indent=2))
    audit("ok")
    return clean_rows, clean_matrix, kept_names, summary
