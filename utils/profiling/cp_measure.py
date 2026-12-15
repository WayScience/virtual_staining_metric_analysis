"""Full-field CP measurements with compact labels in canonical object order."""

from functools import partial
from itertools import combinations

import numpy as np
import pandas as pd

from . import recipe

GEOMETRY = ("sizeshape", "zernike", "feret")


def compact_labels(mask, labels):
    """Explicit 1..N relabeling in supplied object order (including gapped IDs)."""
    labels = np.asarray(labels, dtype=np.int64)
    if len(labels) != len(np.unique(labels)) or (labels <= 0).any():
        raise ValueError("Expected distinct positive labels")
    # Avoid allocating a lookup indexed by potentially huge original label IDs.
    order = np.argsort(labels)
    sorted_labels = labels[order]
    positions = np.searchsorted(sorted_labels, mask)
    result = np.zeros(mask.shape, dtype=np.int32)
    if len(labels):
        valid = positions < len(labels)
        valid &= sorted_labels[np.minimum(positions, len(labels) - 1)] == mask
        result[valid] = order[positions[valid]] + 1
    if set(np.unique(result)) - {0} != set(range(1, len(labels) + 1)):
        raise ValueError("Selected reference label is absent from mask")
    return result


def _overlap_with_undefined(first, second, mask):
    """Keep upstream overlap semantics, but its Python 0/0 is undefined, not fatal."""
    from cp_measure.core.measurecolocalization import get_correlation_overlap_ind
    from scipy.ndimage import find_objects

    names = ("Correlation_Overlap", "Correlation_K_1", "Correlation_K_2")
    result = {name: [] for name in names}
    for label, region in enumerate(find_objects(mask), 1):
        if region is None:
            raise ValueError("Overlap requires contiguous labels")
        try:
            measured = get_correlation_overlap_ind(
                first[region], second[region], mask[region] == label
            )
        except ZeroDivisionError:
            # Upstream explicitly converts squared sums to Python float, so
            # np.errstate cannot handle the zero denominator for empty signal.
            measured = dict.fromkeys(names, np.nan)
        for name in names:
            result[name].append(measured[name])
    return result


def measurements():
    import cp_measure
    from cp_measure.bulk import get_core_measurements, get_correlation_measurements

    cp_measure.set_accelerator(None)
    core = get_core_measurements(legacy=True, sanitize=False)
    pairs = get_correlation_measurements(sanitize=False)
    pairs["overlap"] = _overlap_with_undefined
    pairs["costes"] = partial(pairs["costes"], scale_max=65535)
    unknown = set(recipe.CP_FAMILIES) - core.keys() - pairs.keys()
    if unknown:
        raise ValueError(f"Unknown CP families {unknown}")
    for key in recipe.CP_FAMILIES:
        if key == "texture":
            for scale in recipe.TEXTURE_SCALES:
                fn = partial(core[key], scale=scale, gray_levels=recipe.GRAY_LEVELS)
                yield f"texture_s{scale}", 1, fn
        elif key in core:
            yield key, int(key not in GEOMETRY), core[key]
        elif recipe.CHANNEL_PAIRS:
            yield key, 2, pairs[key]


def measure(images, anchors, masks, objects):
    """Measure shared cells once and broadcast their features to their nuclei."""
    images = {key: np.asarray(x, dtype=np.float64) / 65535 for key, x in images.items()}
    if any(not np.isfinite(x).all() or x.min() < 0 or x.max() > 1 for x in images.values()):
        raise ValueError("CP requires finite raw intensities in [0, 65535]")
    functions = list(measurements())
    for compartment in recipe.COMPARTMENTS:
        ids = anchors.object_id if compartment == "nuclei" else anchors.matched_cell_id
        unique = sorted(ids.unique())
        labels = objects.loc[objects.compartment.eq(compartment)].set_index("object_id").label
        mask = compact_labels(masks[compartment], labels.loc[unique])
        columns = {}
        for family, count, fn in functions:
            for channels in combinations(images, count):
                prefix = "/".join((compartment, *channels, family))
                try:
                    if count == 2:
                        result = fn(images[channels[0]], images[channels[1]], mask)
                    else:
                        result = fn(mask, images[channels[0]] if channels else None)
                except Exception as error:
                    raise RuntimeError(
                        f"CP failed for {anchors.fov_id.iloc[0]}/{prefix}"
                    ) from error
                for name, vector in sorted(result.items()):
                    if np.shape(vector) != (len(unique),):
                        raise ValueError(f"Misaligned measurements for {prefix}/{name}")
                    columns[f"{prefix}/{name}"] = vector
        block = pd.DataFrame(columns, index=unique, dtype="float32")
        yield block.loc[ids].reset_index(drop=True).replace([np.inf, -np.inf], np.nan)
