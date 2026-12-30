"""Plotting IQA metric vs degradation ANOVA results."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

METRICS = {
    "dists": "#1F78B4",
    "lpips": "#5E3C99",
    "foreground_ssim": "#66C2A5",
    "ssim": "#1B9E77",
    "foreground_psnr": "#FDB863",
    "psnr": "#E66101",
    "mae": "#9E9E9E",
    "spectral_pcc": "#AA3377",
}
FAMILIES = {
    "gauss_noise": "Gaussian\nnoise",
    "random_gamma": "Gamma\ncorrection",
    "dilate": "Dilate",
    "erode": "Erode",
    "elastic_grid": "Elastic\ngrid",
    "gaussian_blur": "Gaussian\nblur",
}
FACTORS = ["cell_line", "seeding_density", "channel"]
SEVERITY = "parameter_value"
COMPONENTS = {
    "Severity": ([SEVERITY], "#F1A340"),
    "Severity interactions": ([f"{factor}:{SEVERITY}" for factor in FACTORS], "#D62728"),
    "Other main effects": (FACTORS, "#3B4CC0"),
    "Other interactions": (
        ["cell_line:seeding_density", "cell_line:channel", "seeding_density:channel"],
        "#7B8FD8",
    ),
    "Residual": (["Residual"], "#BDBDBD"),
}


def _radar(data: pd.DataFrame, panels: dict, spokes: dict, limit: float, single_row: bool = False):
    """Create radar plots for ANOVA results."""

    # Determine the number of columns and rows for the radar plot grid.
    cols = len(panels) + 1 if single_row else (3 if len(panels) == 8 else 4)
    rows = (len(panels) + cols) // cols
    fig, axes = plt.subplots(
        rows,
        cols,
        figsize=(3.8 * cols, 3.8 * rows),
        subplot_kw={"polar": True},
        layout="constrained",
    )

    # Compute the angles for the radar plot spokes.
    angles = np.linspace(0, 2 * np.pi, len(spokes) + 1)
    # Plot each panel as a radar plot.
    for ax, (key, title) in zip(axes.flat, panels.items()):
        # Extract the values for the current panel and initialize the lower bound for stacking.
        values = data.loc[key].loc[list(spokes)].to_numpy()
        lower = np.zeros_like(angles)

        # Plot each component (variance explained contribution) as a filled sector (pizza slice) area in the radar plot.
        for column, (_, color) in zip(values.T, COMPONENTS.values(), strict=True):
            upper = lower + np.r_[column, column[0]]
            ax.fill_between(angles, lower, upper, color=color, alpha=0.7)
            ax.plot(angles, upper, color=color, lw=1)
            lower = upper
        ax.set_theta_zero_location("N")
        ax.set_theta_direction(-1)
        ax.set_xticks(angles[:-1], list(spokes.values()), fontsize=8)

        # Adjust the alignment of the x-axis tick labels based on their position around the radar plot.
        for tick, x in zip(ax.get_xticklabels(), np.sin(angles[:-1])):
            tick.set_ha("center" if abs(x) < 0.01 else "left" if x > 0 else "right")
        ax.set_yticks(range(20, 101, 20), labels=[f"{v}%" for v in range(20, 101, 20)], fontsize=7)
        ax.set_ylim(0, limit)
        ax.set_title(title.replace("\n", " "), pad=16)
        ax.grid(alpha=0.3)
    for ax in axes.flat[len(panels) :]:
        ax.set_axis_off()
    # Create legend for the radar plot indicating the ANOVA components.
    handles = [Patch(color=c, alpha=0.7, label=k) for k, (_, c) in COMPONENTS.items()]
    axes.flat[-1].legend(handles=handles, loc="center", frameon=False, title="Summed η²")
    return fig


def anova_plots(anova: pd.DataFrame, folder: Path) -> dict:
    """
    Entry point for generating ANOVA plots.
    Takes the ANOVA results as a DataFrame and a folder path to save the plots.

    :param anova: DataFrame containing ANOVA results.
    :param folder: Path to the folder where plots will be saved.
    :return: Dictionary mapping plot names to their file paths.
    """
    folder.mkdir(parents=True, exist_ok=True)
    paths = {}

    # Helper function to save a figure to the specified folder and update the paths dictionary.
    def save(fig, name, close=True):
        paths[name] = folder / f"{name}.png"
        fig.savefig(paths[name], dpi=200, bbox_inches="tight")
        if close:
            plt.close(fig)

    index = pd.MultiIndex.from_product([list(METRICS), list(FAMILIES)])
    terms = [t for group, _ in COMPONENTS.values() for t in group]
    wide = anova.pivot(index=["metric_name", "transform_name"], columns="term", values="eta2")
    wide = wide.reindex(index=index, columns=terms) * 100
    if wide.isna().any().any() or len(anova) != wide.size:
        raise ValueError("Expected all 11 terms for every production metric and family")
    limit = max(100, wide.sum(axis=1).max()) + 2
    metrics = {
        key: key.upper().replace("FOREGROUND_", "Foreground\n").replace("_", " ") for key in METRICS
    }

    # Define colors for the different ANOVA components.
    colors = [
        "#E69F00",
        "#D55E00",
        "#CC79A7",
        "#A6761D",
        "#0072B2",
        "#009E73",
        "#6A3D9A",
        "#8DA0CB",
        "#66C2A5",
        "#B2ABD2",
        "#9E9E9E",
    ]

    # Create the horizontal stacked bar plot for ANOVA effect sizes by metric and family.
    fig, ax = plt.subplots(figsize=(11, 16))
    y = np.arange(len(wide))
    left = np.zeros(len(y))
    # Plot each ANOVA term as a horizontal bar segment with the corresponding color and hatch pattern.
    for term, color in zip(terms, colors, strict=True):
        label = term.replace(SEVERITY, "severity").replace("_", " ").replace(":", " × ")
        hatch = ".." if ":" in term else "//" if term in FACTORS else None
        ax.barh(
            y,
            wide[term],
            left=left,
            label=label.capitalize(),
            color=color,
            edgecolor="white",
            linewidth=0.3,
            hatch=hatch,
        )
        left += wide[term].to_numpy()

    ax.set_yticks(y, [FAMILIES[k].replace("\n", " ") for _, k in index], fontsize=9)
    ax.set(xlim=(0, limit), ylim=(len(y) - 0.5, -0.5), xlabel="Type II η² (%)")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=8)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.04), ncol=3, frameon=False)

    # Annotate the y-axis with metric labels and draw colored bars for each metric.
    for i, (key, label) in enumerate(metrics.items()):
        start = i * len(FAMILIES)
        midpoint = start + (len(FAMILIES) - 1) / 2
        ax.text(-0.17, midpoint, label, ha="right", va="center", transform=ax.get_yaxis_transform())
        ax.plot(
            [0, 0],
            [start - 0.4, start + len(FAMILIES) - 0.6],
            color=METRICS[key],
            linewidth=4,
            clip_on=False,
            solid_capstyle="butt",
        )
    save(fig, "anova_metric_color", close=False)
    for line in ax.lines:
        line.set_color("black")
    save(fig, "anova")

    grouped = pd.DataFrame({k: wide[cols].sum(axis=1) for k, (cols, _) in COMPONENTS.items()})
    save(_radar(grouped, metrics, FAMILIES, limit), "anova_radar")
    by_family = grouped.swaplevel().sort_index()
    save(_radar(by_family, FAMILIES, metrics, limit), "anova_radar_by_degradation")
    save(_radar(by_family, FAMILIES, metrics, limit, True), "anova_radar_by_degradation_single_row")
    return paths
