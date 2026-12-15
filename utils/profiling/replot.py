"""Regenerate UMAP figures without recomputing coordinates."""

import pandas as pd

from .progress import stage
from .report import PLOT_KEYS, plot


def replot_profiles(root):
    """Replot saved coordinates under a run root or a single backend root."""
    root = root.resolve()
    backends = (root,) if root.name in ("cp", "morphem") else (root / "cp", root / "morphem")
    found = False
    for backend in backends:
        folder = backend / "report" / "processed"
        for path in sorted(folder.rglob("coordinates.parquet")):
            if not (path.parent / "_SUCCESS").is_file():
                continue
            label = f"{backend.name}/{path.parent.relative_to(folder).as_posix()}"
            with stage(label, "Redrawing UMAP from saved coordinates"):
                rows = pd.read_parquet(path, columns=["UMAP1", "UMAP2", *PLOT_KEYS])
                plot(rows, label, path.parent)
            found = True
    if not found:
        raise ValueError(f"No completed report groups with saved UMAP coordinates under {root}")
