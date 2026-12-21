"""Export receipe for PedCP90 U2-OS training collections"""

from io import BytesIO
from itertools import product

import numpy as np
import pandas as pd
from datasets import Features, Image, Value
from PIL import Image as PILImage

from utils.fov_ingestion.collection import MicroscopyCollection
from utils.pedcp_data_integration.recipe import CORRECTED_CHANNELS

SIZE = 256
# Five evenly spaced, edge-anchored crops on each 1080 px axis. No subsampling.
GRID = tuple(product((0, 206, 412, 618, 824), repeat=2))
CHANNELS = tuple(CORRECTED_CHANNELS.values())
MASKS = {"mask": "cells", "nuclei_mask": "nuclei"}
IMAGES = ("IllumBrightfield", "IllumDNA", "IllumRNA", "IllumMito", "IllumAGP", "IllumER")
EXPECTED = {("intensity", name) for name in CHANNELS} | {
    ("labels", name) for name in MASKS.values()
}
FEATURES = Features(
    {
        **{key: Image() for key in (*IMAGES, *MASKS)},
        **{
            key: Value("string")
            for key in ("dataset_id", "fov_id", "tile_id", "plate", "well", "cell_line")
        },
        **{
            key: Value("int32")
            for key in (
                "site",
                "seeding_density",
                "tile_index",
                "tile_x",
                "tile_y",
                "tile_width",
                "tile_height",
            )
        },
        "time_point": Value("float64"),
        "all_fluorescence_nonconstant": Value("bool"),
    }
)


def _image(array, fmt):
    """Encode a single image array into the specified format and return as a dictionary."""
    with BytesIO() as buffer:
        PILImage.fromarray(array).save(buffer, format=fmt)
        return {"bytes": buffer.getvalue(), "path": None}


def tiles(collection: MicroscopyCollection, frame: pd.DataFrame):
    """Encode aligned tiles (subregions of the FOV) once per FOV.

    :param collection: The microscopy collection containing the FOVs.
    :param frame: A DataFrame containing metadata for each FOV.
    :yield: A dictionary representing an encoded tile with associated metadata.
    """
    for row in frame.itertuples(index=False):
        planes = collection.read_fov(row.fov_id, normalize=False)
        if planes.keys() != EXPECTED:
            raise ValueError(f"{row.fov_id}: expected six Illum channels and two masks")
        for ch in CHANNELS:
            planes["intensity", ch] = planes["intensity", ch].astype(np.float32, copy=False)
        if any(a.shape != (1080, 1080) or not np.isfinite(a).all() for a in planes.values()):
            raise ValueError(f"{row.fov_id}: expected finite 1080 × 1080 planes")
        for index, (y, x) in enumerate(GRID):
            area = np.s_[y : y + SIZE, x : x + SIZE]
            images = {ch: planes["intensity", ch][area] for ch in CHANNELS}
            yield {
                **{ch: _image(a, "TIFF") for ch, a in images.items()},
                **{
                    key: _image((planes["labels", label][area] > 0).astype(np.uint8), "PNG")
                    for key, label in MASKS.items()
                },
                "dataset_id": row.dataset_id,
                "fov_id": row.fov_id,
                "tile_id": f"{row.fov_id}:{index}",
                "tile_index": index,
                "tile_x": x,
                "tile_y": y,
                "tile_width": SIZE,
                "tile_height": SIZE,
                "plate": row.plate,
                "well": row.well,
                "site": row.site,
                "cell_line": row.cell_line,
                "seeding_density": row.seeding_density,
                "time_point": row.time_point,
                "all_fluorescence_nonconstant": all(
                    images[ch].max() > images[ch].min() for ch in IMAGES[1:]
                ),
            }
