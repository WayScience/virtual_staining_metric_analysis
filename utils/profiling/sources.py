"""
Opens collections and checks that reference and variant images agree on channels, dimensions, and mask identities.
"""

import os

import pandas as pd

from utils.fov_ingestion.collection import MicroscopyCollection


def open_collection(value):
    return value if isinstance(value, MicroscopyCollection) else MicroscopyCollection(value)


def common_channels(sources):
    return sorted(
        set.intersection(
            *(set(s.images.loc[s.images.role.eq("intensity"), "channel"]) for s in sources)
        )
    )


def source_descriptions(sources, output, ids, channels, labels):
    reference = sources[0]
    if reference.spec.get("kind") == "degradation":
        raise ValueError("Expected the original reference collection")
    if len({s.fingerprint for s in sources}) != len(sources):
        raise ValueError("Duplicate source collections")
    if not channels or len(set(channels)) != len(channels):
        raise ValueError("Select nonempty, distinct channels")
    if labels is not None and (
        len(labels) != len(sources) - 1 or any(not isinstance(s, str) or not s for s in labels)
    ):
        raise ValueError("Provide one nonempty label per variant")

    keys = pd.MultiIndex.from_product([ids, channels], names=["fov_id", "channel"])
    geometry = ["mask_set_id", "height", "width"]
    ref_fovs = reference.fovs.set_index("fov_id").loc[ids, geometry]
    ref_ids = None
    descriptions = []
    for i, source in enumerate(sources):
        if output.is_relative_to(source.root) or source.root.is_relative_to(output):
            raise ValueError("Profile output must be separate from image collections")
        if i:
            if source.spec.get("reference_fingerprint") != reference.fingerprint:
                raise ValueError("Variant belongs to a different reference")
            transform = source.spec.get("transform", {})
            if transform.get("mask_policy", source.spec.get("mask_policy")) != "fixed_reference":
                raise ValueError("Variant requires fixed-reference masks")
        fovs = source.fovs.set_index("fov_id").loc[ids, geometry]
        if not fovs.eq(ref_fovs).all().all():
            raise ValueError("Reference and variant mask identity or FOV dimensions differ")
        selected = source.images.loc[
            source.images.role.eq("intensity")
            & source.images.fov_id.isin(ids)
            & source.images.channel.isin(channels)
        ]
        images = selected.set_index(["fov_id", "channel"], verify_integrity=True).reindex(keys)
        if images.image_id.isna().any():
            raise ValueError("A selected FOV is missing a requested channel")
        if i == 0:
            ref_ids = images.image_id
        if not images.reference_image_id.equals(ref_ids):
            raise ValueError("Image reference mapping differs")
        if not (images.intensity_scale.eq("raw") & images.normalization_divisor.eq(65535)).all():
            raise ValueError("Profiling requires raw intensities with divisor 65535")
        sid = "source_" + source.fingerprint[:24]
        info = {
            "source_id": sid,
            "dataset_id": source.spec["dataset_id"],
            "fingerprint": source.fingerprint,
            "uri": os.path.relpath(source.root, output),
            "variant_id": source.spec.get("variant_id", sid) if i else "reference",
        }
        if labels is not None:
            info["label"] = labels[i - 1] if i else "Reference"
        descriptions.append(info)
    return descriptions
