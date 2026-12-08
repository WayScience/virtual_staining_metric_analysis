"""
Sample reproducibly a set of objects (single cell identifies) that enters profiling.
This is needed to reduce the computational load and fairly sample from the dataset
    in presence of varying seeding densities.
"""

import numpy as np
import pandas as pd

from utils.fov_ingestion.writer import digest

from . import recipe
from .progress import stage


def masks_for(reference, fid):
    """Retrieve the nuclear and cellular masks for a given FOV."""
    planes = reference.read_fov(fid, channels=[], include_masks=True)
    return {key: planes["labels", key] for key in ("nuclei", "cells")}


def candidates(reference, fid):
    """Generate candidate nuclei for profiling from FOV."""
    masks = masks_for(reference, fid)
    nuclei, cells = masks["nuclei"], masks["cells"]
    objects, links = reference.object_tables(fid)
    nuclear = objects.loc[objects.compartment.eq("nuclei")]

    # Ensure nuclear labels are consistent with the mask and unique.
    if set(np.unique(nuclei)) - {0} != set(nuclear.label) or nuclear.label.duplicated().any():
        raise ValueError(f"{fid}: inconsistent nuclear labels")
    labels = objects.loc[objects.compartment.eq("cells")].set_index("object_id").label
    matches = links.loc[links.is_best_match.eq(True)].set_index("nucleus_id")
    if not matches.index.is_unique or not labels.index.is_unique:
        raise ValueError(f"{fid}: ambiguous nucleus-cell links")

    # Define the crop size for extracting nuclear regions.
    size = recipe.CROP_SIZE
    # Iterate over each nuclear object to determine if it is a valid candidate for profiling.
    for obj in nuclear.itertuples():
        if obj.object_id not in matches.index:
            continue
        # Skip nuclei that do not have a corresponding best-match cell.
        cell = matches.at[obj.object_id, "cell_id"]
        region = np.s_[obj.y0 : obj.y1, obj.x0 : obj.x1]
        foreground = nuclei[region] == obj.label
        if pd.isna(cell) or not np.all(cells[region][foreground] == labels[cell]):
            continue
        y, x = int(obj.centroid_y + 0.5), int(obj.centroid_x + 0.5)
        if nuclei[y, x] != obj.label:
            # A concave nucleus can have its centroid outside the mask.
            yy, xx = np.nonzero(foreground)
            yy, xx = yy + obj.y0, xx + obj.x0
            nearest = np.argmin((yy - obj.centroid_y) ** 2 + (xx - obj.centroid_x) ** 2)
            y, x = yy[nearest], xx[nearest]
        y0, x0 = y - size // 2, x - size // 2
        if min(y0, x0) >= 0 and y0 + size <= nuclei.shape[0] and x0 + size <= nuclei.shape[1]:
            yield fid, obj.object_id, cell, y0, x0, y0 + size, x0 + size


def sample(reference, ids, seed):
    """Sample nuclei for profiling across multiple FOVs based on the given seed."""
    rows = []
    with stage("prepare", f"Reading masks for {len(ids):,} FOVs") as update:
        for i, fid in enumerate(ids, 1):
            rows.extend(candidates(reference, fid))
            update(f"{i:,}/{len(ids):,} FOVs | {len(rows):,} eligible nuclei")
    if not rows:
        raise ValueError("No eligible nuclei")
    fields = ["fov_id", "object_id", "matched_cell_id", "y0", "x0", "y1", "x1"]
    strata = list(recipe.STRATA)
    metadata = reference.metadata()[
        list(dict.fromkeys(["fov_id", "cell_line", "seeding_density", *strata]))
    ]
    frame = pd.DataFrame(rows, columns=fields).merge(metadata, how="left", validate="m:1")
    if frame[strata].isna().any().any() or frame.object_id.duplicated().any():
        raise ValueError("Missing stratum values or duplicate reference IDs")
    # Round-robin over FOVs within each stratum, using the original hash ranking.
    frame["_rank"] = [digest([seed, oid]) for oid in frame.object_id]
    frame = frame.sort_values("_rank")
    frame["_round"] = frame.groupby("fov_id").cumcount()
    frame["_field"] = frame.fov_id.map({fid: digest([seed, fid]) for fid in ids})
    ranked = frame.sort_values(["_round", "_field"])
    selected = ranked.groupby(strata, observed=True).head(recipe.MAX_PER_STRATUM)
    return (
        selected[list(dict.fromkeys(fields + list(metadata)))]
        .sort_values(["fov_id", "object_id"])
        .reset_index(drop=True)
    )
