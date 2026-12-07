"""Build diagnostic PCA/UMAP previews of paired profiles from a completed run."""

import json
from importlib.metadata import version
from pathlib import Path

import numpy as np

from utils.fov_ingestion.writer import digest

from . import recipe
from .preprocessing import clean_cp, fit_pca95
from .progress import stage
from .report_data import IDENTITY, STRATA, file_hash, inside, load_run, preview_matrices
from .sampling import select_preview
from .writer import atomic_json, locked_output


def _plot(rows, sources, folder, space):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    facet_keys = ["cell_line", "seeding_density"]
    facets = rows[facet_keys].drop_duplicates().sort_values(facet_keys)
    # Page facets to keep both image dimensions and live figure memory bounded.
    for page, start in enumerate(range(0, len(facets), 12), 1):
        subset = facets.iloc[start : start + 12]
        fig = Figure(figsize=(12, 3.4 * ((len(subset) + 2) // 3)), layout="constrained")
        FigureCanvasAgg(fig)
        axes = fig.subplots((len(subset) + 2) // 3, 3, squeeze=False).ravel()
        for ax, (line, density) in zip(axes, subset.itertuples(index=False, name=None)):
            panel = rows.loc[rows.cell_line.eq(line) & rows.seeding_density.eq(density)]
            for i, source in enumerate(sources):
                group = panel.loc[panel.source_id.eq(source["source_id"])]
                ax.scatter(
                    group.UMAP1,
                    group.UMAP2,
                    s=8,
                    alpha=0.65,
                    color=f"C{i % 10}",
                    marker=["o", "^", "s", "D"][i // 10 % 4],
                    label=source["label"],
                )
            ax.set(title=f"{line} · density {density}", xlabel="UMAP 1", ylabel="UMAP 2")
            ax.set_xlim(rows.UMAP1.min() - 1, rows.UMAP1.max() + 1)
            ax.set_ylim(rows.UMAP2.min() - 1, rows.UMAP2.max() + 1)
        for ax in axes[len(subset) :]:
            ax.set_visible(False)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(
            handles, labels, loc="outside lower center", ncol=min(4, len(sources)), fontsize=7
        )
        fig.suptitle(f"{space}: joint reference + source diagnostic preview")
        fig.savefig(folder / f"preview_{page}.png", dpi=140)
        fig.clear()


def _embed(values, rows, sources, folder, space, seed):
    rows.to_parquet(folder / "profiles.parquet", index=False)
    reason = None
    if rows.reference_row.nunique() < 2 or len(values) < 4:
        reason = "too few objects/profiles (need >=2 objects and >=4 profiles)"
    elif not values.shape[1]:
        reason = "no usable features"
    elif not np.isfinite(values).all():
        raise ValueError("Nonfinite prepared features")
    elif not np.any(np.var(values, axis=0) > 0):
        reason = "zero total variance"
    if reason:
        return {"status": "skipped", "reason": reason, "n_profiles": len(rows)}
    with stage(
        f"report:{space}",
        f"Fitting PCA | {values.shape[0]:,} profiles × {values.shape[1]:,} features",
    ):
        scores, model = fit_pca95(values)
    np.savez(folder / "pca_model.npz", **model)
    np.save(folder / "pca_scores.npy", scores)

    settings = {
        "n_neighbors": min(recipe.UMAP_NEIGHBORS, len(scores) - 1),
        "min_dist": recipe.UMAP_MIN_DIST,
        "n_components": 2,
        "random_state": seed,
        "transform_seed": seed,
        "n_jobs": 1,
        "init": "random",
        "metric": "euclidean",
    }
    with stage(
        f"report:{space}",
        f"Fitting seeded UMAP | {len(scores):,} profiles × {scores.shape[1]:,} PCs",
    ):
        from umap import UMAP

        coordinates = UMAP(**settings).fit_transform(scores)
    if not np.isfinite(coordinates).all():
        raise ValueError("UMAP produced nonfinite coordinates")
    result = rows.copy()
    result[["UMAP1", "UMAP2"]] = coordinates
    result.to_parquet(folder / "coordinates.parquet", index=False)
    atomic_json(folder / "umap_parameters.json", settings)
    with stage(f"report:{space}", "Rendering preview figures"):
        _plot(result, sources, folder, space)
    return {
        "status": "complete",
        "n_profiles": len(rows),
        "n_objects": rows.reference_row.nunique(),
        "n_features": values.shape[1],
        "n_pca_components": scores.shape[1],
    }


def _render_spaces(run, selected, output, seed):
    rows, arrays, features = preview_matrices(run, selected)
    spaces = {}
    for comp, matrix in arrays.items():
        space = f"cp_{comp}" if run.catalog is not None else "morphem_joint"
        folder = output / space
        folder.mkdir(exist_ok=True)
        frame = rows[comp]
        before = frame.reference_row.nunique()
        reason = None
        features.to_csv(folder / "features.csv", index=False)
        if run.catalog is not None:
            with stage(
                f"report:{space}", f"Applying paired CP quality control | {len(frame):,} profiles"
            ):
                frame, matrix, decisions, qc, model, reason = clean_cp(
                    matrix, frame, features, run.sources[0]["source_id"]
                )
            decisions.to_csv(folder / "feature_decisions.csv", index=False)
            qc.to_parquet(folder / "pair_qc.parquet", index=False)
            np.savez(folder / "preprocessing_model.npz", **model)
        if reason:
            frame.to_parquet(folder / "profiles.parquet", index=False)
            result = {"status": "skipped", "reason": reason, "n_profiles": len(frame)}
        else:
            result = _embed(matrix, frame, run.sources, folder, space, seed)
        if result["status"] == "skipped":
            print(f"[report:{space}] Skipped | {result['reason']}", flush=True)
        spaces[space] = {
            **result,
            "n_objects_before_qc": before,
            "n_objects_retained": frame.reference_row.nunique(),
        }
    return spaces


def _cached_summary(output, request):
    marker = output / "_SUCCESS"
    if not marker.exists():
        return None
    summary = json.loads((output / "summary.json").read_text())
    if marker.read_text().strip() != digest(summary) or summary["request_hash"] != digest(request):
        raise ValueError("Report completion marker differs from its configuration")
    for name, expected in summary["output_hashes"].items():
        if file_hash(inside(output, name)) != expected:
            raise ValueError(f"Report artifact changed: {name}")
    return summary


def report(run, output=None, *, preview_limit=recipe.PREVIEW_LIMIT, seed=recipe.SEED):
    """Sample matched objects, fit one map per feature space, and save its inputs."""
    root = Path(run).resolve()
    output = (root / "report" if output is None else Path(output)).resolve()
    if root.is_relative_to(output) or any(
        output.is_relative_to(root / name) for name in ("shards", "anchors", "warnings")
    ):
        raise ValueError("Report output must be separate from extraction artifacts")
    data = load_run(root)
    for collection in data.collections:
        if output.is_relative_to(collection.root) or collection.root.is_relative_to(output):
            raise ValueError("Report output must be separate from image collections")
    eligible = (
        data.anchors.loc[data.anchors.eligible]
        .drop(columns=data.metadata.columns, errors="ignore")
        .merge(data.metadata.reset_index(), on="fov_id", validate="many_to_one")
    )
    with stage(f"report:{root.name}", f"Selecting up to {preview_limit:,} preview nuclei"):
        selected = select_preview(eligible, preview_limit, seed)
    request = {
        "version": "profile-preview-v1",
        "run": str(root),
        "input_hashes": data.hashes,
        "preview_limit": preview_limit,
        "seed": seed,
        "sources": data.sources,
        "selection_hash": digest(selected[IDENTITY].to_json()),
        "preprocessing": {
            "reference_feature_missing": recipe.MAX_FEATURE_MISSING,
            "pair_missing": recipe.MAX_OBJECT_MISSING,
            "pca_variance": recipe.PCA_VARIANCE,
            "geometry": "excluded",
        },
        "packages": {
            p: version(p) for p in ("numpy", "pandas", "scikit-learn", "umap-learn", "matplotlib")
        },
    }
    # Include customized UMAP settings when they differ from the original report format.
    if (recipe.UMAP_NEIGHBORS, recipe.UMAP_MIN_DIST) != (30, 0.15):
        request["umap"] = [recipe.UMAP_NEIGHBORS, recipe.UMAP_MIN_DIST]
    with locked_output(output, "report.json", request, ".report.lock"):
        cached = None
        if (output / "_SUCCESS").is_file():
            with stage(f"report:{root.name}", "Checking completed preview for reuse"):
                cached = _cached_summary(output, request)
                data.check_inputs()
        if cached is not None:
            print(f"[report:{root.name}] Reused completed preview | {output}", flush=True)
            return cached
        selected.to_parquet(output / "selected_anchors.parquet", index=False)
        coverage = (
            eligible.groupby(STRATA, observed=True).size().rename("available_anchors").to_frame()
        )
        coverage = coverage.join(
            selected.groupby(STRATA, observed=True).size().rename("selected_anchors")
        )
        coverage.fillna(0).to_csv(output / "selection_coverage.csv")
        spaces = _render_spaces(data, selected, output, seed)
        with stage(f"report:{root.name}", "Verifying inputs and finalizing report artifacts"):
            data.check_inputs()
            artifacts = {
                str(p.relative_to(output)): file_hash(p)
                for p in sorted(output.rglob("*"))
                if p.is_file()
                and p.name not in {".report.lock", "summary.json", "_SUCCESS", "_SUCCESS.tmp"}
            }
            summary = {
                "request_hash": digest(request),
                "input_hashes": data.hashes,
                "selection_hash": request["selection_hash"],
                "n_selected_nuclei": len(selected),
                "spaces": spaces,
                "output_hashes": artifacts,
                "caveat": "Coordinates are specific to each backend and compartment.",
            }
            atomic_json(output / "summary.json", summary)
            marker = output / "_SUCCESS.tmp"
            marker.write_text(digest(summary))
            marker.replace(output / "_SUCCESS")
    print(f"[report:{root.name}] Report complete | {output}", flush=True)
    return summary


render_report = report
