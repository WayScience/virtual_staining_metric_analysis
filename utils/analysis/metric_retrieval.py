"""Distortion and Retrieval analysis summary plots"""

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from utils.pedcp_workflow import WorkflowPaths
from utils.project_config import load_project_config

from .joint import binned_corr, joint_cp, joint_morphem, metric_losses
from .retrieval import TARGETS, WELL, retrieval_map, well_profiles

CONDITION = ["backend", "target", "query_sigma", "gallery_sigma"]


def well_losses(sample, sources, sigma):
    """Compute complete cell/nuclei per channel profile space distortion means (loss), weighting FOVs equally per well."""
    paths = WorkflowPaths(load_project_config())
    root = paths.reference.parent / "iqa_metrics" / "production"
    spec = json.loads((root / "run.json").read_text())
    for backend in ("cp", "morphem"):
        cohort = json.loads((paths.profiling / backend / "run.json").read_text())["cohort"]
        if spec["profiling_cohort"] != cohort or spec["channels"] != cohort["channels"]:
            raise ValueError(f"Expected matched production {backend} and IQA runs")
    if sources.source_id.iloc[0] != spec["sources"][0]:
        raise ValueError("Reference source mismatch")
    levels = {}
    for blur, sid in zip(sigma[1:], sources.source_id.iloc[1:], strict=True):
        i = spec["sources"].index(sid)
        loss = metric_losses(root, spec, i, sample.index).dropna()
        pooled = loss.T.groupby(level="metric_name").mean().T[spec["metrics"]]
        fields = pooled.join(sample[WELL]).groupby([*WELL, "fov_id"]).mean()
        levels[blur] = fields.groupby(level=WELL).mean()
    return pd.concat(levels, names=["query_sigma"])


def metric_retrieval(*, per_line=500, bins=10):
    """Correlate loss with AP across eligible wells"""
    wells, sigma, profiles, sample, sources = well_profiles(
        per_line=per_line, return_alignment=True
    )

    # Compute well-level distortion losses for each blur level
    losses = well_losses(sample, sources, sigma)
    queries = retrieval_map(wells, sigma, profiles, per_query=True)
    paired = queries.join(losses, on=["query_sigma", *WELL], validate="many_to_one")

    # Group by condition and compute correlations for each group
    parts = {}
    for key, group in paired.groupby(CONDITION):
        values = group[[*losses.columns, "AP"]].dropna()
        stats = pd.DataFrame(index=losses.columns.rename("metric_name"))
        stats["eligible"] = len(group)
        stats["paired"] = len(values)
        stats["spearman"] = values.corr(method="spearman", min_periods=3)["AP"]
        stats["binned"] = binned_corr(values, bins)["AP"] if len(values) >= 3 else float("nan")
        parts[key] = stats
    return paired, pd.concat(parts, names=CONDITION).reset_index()


def distortion_correlations(*, per_line=500, bins=10):
    """Collect fixed-blur field and within-line whole-group correlations."""
    parts = []
    # Iterate over backends and compute correlations for each
    for backend, analyze in [("CP", joint_cp), ("MorphEm", joint_morphem)]:
        # Compute field-level correlations for the current backend
        fields, rho, _, binned = analyze(per_line=per_line, bins=bins)
        # Iterate over sources and compute field-level correlations for each source
        for source, data in fields.groupby(level="source"):
            # Compute correlations for the current source's field-level data
            field = pd.DataFrame(
                {
                    "spearman": data.corr(method="spearman")["distance"],
                    "binned": binned_corr(data, bins)["distance"],
                }
            ).drop("distance")
            parts.append(
                field.reset_index(names="metric_name").assign(
                    backend=backend, target="FOV distortion", source=source
                )
            )

        # Compute whole-group correlations for the current backend
        def whole_groups(table):
            if "family" in table.columns.names:
                table = table.xs("all", axis=1, level="family")
            return table.stack(list(table.columns.names))

        # Compute nucleus-level correlations for the current backend
        nuclei = pd.DataFrame({"spearman": whole_groups(rho), "binned": whole_groups(binned)})
        parts.append(nuclei.reset_index().assign(backend=backend, target="Nucleus distortion"))
    return pd.concat(parts, ignore_index=True)


def correlation_distributions(blurred, distortion, method, label, *, condensed=False):
    """Compare signed distributions and absolute strength without pooling endpoints."""

    # Determine which panels to display based on whether condensed view is requested
    panels = ["All retrieval", "FOV distortion", "Nucleus distortion", *TARGETS]
    if condensed:  # Use condensed panel layout for plotting
        panels = ["Cell line + density", "FOV distortion", "Nucleus distortion"]

    # Combine blurred and distortion data for plotting distributions
    data = pd.concat(
        [blurred.assign(target="All retrieval"), blurred, distortion], ignore_index=True
    )

    # Drop rows with missing values for the selected method before grouping
    data = data.dropna(subset=[method])
    grouped = data.groupby(["target", "backend", "metric_name"])[method]

    # Compute summary statistics for each group of target, backend, and metric_name
    summary = grouped.agg(
        n="size",
        median="median",
        iqr=lambda x: x.quantile(0.75) - x.quantile(0.25),
        median_abs=lambda x: x.abs().median(),
        max_abs=lambda x: x.abs().max(),
        near_zero=lambda x: x.abs().lt(0.1).mean(),
    )

    # Determine the order of metrics based on the median absolute Spearman correlation in the blurred data
    strength = blurred.spearman.abs().groupby(blurred.metric_name).median()
    order = strength.sort_values(ascending=False).index
    colors = {"CP": "#0072B2", "MorphEm": "#D55E00"}
    rows = len(panels) // 3
    height = 4 * rows + 0.55
    fig, axes = plt.subplots(rows, 3, figsize=(15, height), sharex=True, sharey=True)
    y = np.arange(len(order))

    # Iterate over each panel and plot the corresponding distributions
    for ax, panel in zip(axes.flat, panels, strict=True):
        ax.axvspan(-0.1, 0.1, color="#eeeeee")
        ax.axvline(0, color="0.45", lw=0.8)
        for offset, (backend, color) in zip([-0.18, 0.18], colors.items()):
            values = [grouped.get_group((panel, backend, m)).to_numpy() for m in order]
            ax.boxplot(
                values,
                positions=y + offset,
                orientation="horizontal",
                widths=0.29,
                patch_artist=True,
                manage_ticks=False,
                boxprops={"facecolor": color, "edgecolor": color, "alpha": 0.65},
                medianprops={"color": "black", "linewidth": 1.3},
                whiskerprops={"color": color},
                capprops={"color": color},
                flierprops={
                    "marker": ".",
                    "markersize": 2,
                    "markeredgecolor": color,
                    "alpha": 0.35,
                },
            )
            if panel == "FOV distortion":
                for row, points in enumerate(values):
                    ax.scatter(
                        points, np.full(len(points), row + offset), color=color, s=12, zorder=4
                    )
        title = f"{panel} retrieval" if panel in TARGETS else panel
        ax.set_title(title, loc="left", fontweight="normal")
        ax.set(xlim=(-1, 1), ylim=(len(y) - 0.5, -0.5))
        ax.set_xticks([-1, -0.5, 0, 0.5, 1], ["−1", "−0.5", "0", "0.5", "1"])
        ax.set_yticks(y, order.str.replace("_", " ").str.upper())
        ax.grid(axis="y", alpha=0.15)
        ax.spines[["top", "right", "left"]].set_visible(False)
    handles = [Patch(color=color, label=name) for name, color in colors.items()]
    fig.subplots_adjust(
        left=0.12,
        right=0.99,
        top=1 - 0.32 / height,
        bottom=0.59 / height,
        wspace=0.065,
        hspace=0.12,
    )
    footer = 0.15 / height
    fig.supxlabel(
        f"{label} · Image loss vs retrieval AP or profile distortion", y=footer, va="center"
    )
    fig.legend(
        handles=handles, loc="center right", bbox_to_anchor=(0.99, footer), ncols=2, frameon=False
    )
    return fig, summary
