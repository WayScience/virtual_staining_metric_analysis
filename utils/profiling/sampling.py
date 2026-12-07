"""
Deterministic reference-nucleus sampling, shared by all profiling backends.
"""

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from utils.fov_ingestion.writer import digest

from . import recipe
from .crops import make_anchors
from .progress import stage


@dataclass(frozen=True)
class SamplingPolicy:
    max_per_stratum: int
    strata: tuple[str, ...] = ("cell_line", "seeding_density", "plate")
    seed: int = 42
    allocation: str = "fov_balanced"

    def descriptor(self):
        if (
            not isinstance(self.max_per_stratum, int)
            or self.max_per_stratum < 1
            or not self.strata
            or len(set(self.strata)) != len(self.strata)
        ):
            raise ValueError("Sampling requires a positive cap and distinct metadata columns")
        if self.allocation not in ("fov_balanced", "uniform_instances"):
            raise ValueError("Unknown sampling allocation")
        return {**asdict(self), "strata": list(self.strata), "version": "reference-sampling-v1"}


def sample_anchors(anchors, metadata, policy):
    """Cap each observed stratum; smaller strata retain all eligible nuclei.

    FOV-balanced allocation takes one randomly ranked nucleus per FOV per round,
    exhausting small FOVs before redistributing their unfilled quota. This is
    intentionally NOT a simple random sample of the pooled cell population.
    """
    policy.descriptor()
    missing = set(policy.strata) - set(metadata.columns)
    if missing:
        raise ValueError(f"Missing sampling metadata columns: {sorted(missing)}")
    meta = metadata[["fov_id", *policy.strata]].copy()
    if meta.fov_id.duplicated().any():
        raise ValueError("Duplicate FOV metadata")
    result = anchors.merge(meta, on="fov_id", how="left", validate="many_to_one")
    if result[list(policy.strata)].isna().any().any():
        raise ValueError("Missing stratum values; correct metadata before sampling")
    if result.object_id.duplicated().any():
        raise ValueError("Reference object IDs must be globally unique")
    result["crop_eligible"] = result.eligible.astype(bool)
    result["selected"] = False
    result["sampling_rank"] = pd.Series(pd.NA, index=result.index, dtype="Int64")
    result["stratum_id"] = [
        digest([str(v) for v in row])
        for row in result[list(policy.strata)].itertuples(index=False, name=None)
    ]
    for _, group in result.loc[result.crop_eligible].groupby("stratum_id", sort=True):
        group = group.copy()
        group["_object_rank"] = [digest([policy.seed, oid]) for oid in group.object_id]
        if policy.allocation == "fov_balanced":
            group["_fov_rank"] = [digest([policy.seed, fid]) for fid in group.fov_id]
            group = group.sort_values(["_object_rank", "object_id"])
            group["_round"] = group.groupby("fov_id").cumcount()
            group = group.sort_values(["_round", "_fov_rank", "fov_id"])
        else:
            group = group.sort_values(["_object_rank", "object_id"])
        result.loc[group.index, "sampling_rank"] = np.arange(1, len(group) + 1)
        result.loc[group.index[: policy.max_per_stratum], "selected"] = True
    result.loc[result.crop_eligible & ~result.selected, "exclusion_reason"] = "stratified_subsample"
    result["eligible"] = result.selected
    return result.sort_values(["fov_id", "object_id"]).reset_index(drop=True)


def reuse_plan(anchors, path):
    """Reuse exact object selection; reject changed cohort, masks or crop policy."""
    saved = pd.read_parquet(path).sort_values(["fov_id", "object_id"]).reset_index(drop=True)
    current = anchors.sort_values(["fov_id", "object_id"]).reset_index(drop=True)
    required = {"selected", "crop_eligible"}
    if not required.issubset(saved.columns):
        raise ValueError("Not a reference sampling plan")
    restored = saved[current.columns].copy()
    restored["eligible"] = saved.crop_eligible
    restored.loc[saved.crop_eligible, "exclusion_reason"] = ""
    pd.testing.assert_frame_equal(restored, current, check_dtype=False)
    if saved.selected.isna().any() or not saved.selected.isin([True, False]).all():
        raise ValueError("Invalid selected flags")
    if (saved.selected & ~saved.crop_eligible).any() or not saved.eligible.equals(saved.selected):
        raise ValueError("Sampling plan includes ineligible anchors")
    return saved


def sampling_summary(plan):
    from .crops import ANCHOR_COLUMNS

    excluded = set(ANCHOR_COLUMNS) | {
        "crop_eligible",
        "selected",
        "sampling_rank",
        "reference_fingerprint",
        "stratum_id",
    }
    metadata_columns = [c for c in plan if c not in excluded]
    summary = (
        plan.groupby("stratum_id", sort=True)
        .agg(
            n_candidates=("object_id", "size"),
            n_crop_eligible=("crop_eligible", "sum"),
            n_selected=("selected", "sum"),
            n_fovs=("fov_id", "nunique"),
        )
        .reset_index()
    )
    return summary.merge(
        plan[["stratum_id", *metadata_columns]].drop_duplicates("stratum_id"),
        on="stratum_id",
        validate="one_to_one",
    )


def select_fovs(sources, fov_ids=None, *, limit=None, seed=42):
    """Validate the entire explicit selection before applying a deterministic cap."""
    common = set.intersection(*(set(source.spec["items"]) for source in sources))
    ids = sorted(common) if fov_ids is None else list(fov_ids)
    if not ids or len(ids) != len(set(ids)) or set(ids) - common:
        raise ValueError("Select nonempty, unique FOV IDs available in every source")
    if limit is not None:
        if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
            raise ValueError("limit must be positive")
        ids = (
            np.random.default_rng(seed)
            .choice(
                sorted(ids),
                size=min(limit, len(ids)),
                replace=False,
            )
            .tolist()
        )
    return sorted(ids)


def reference_anchors(reference, ids, crop_policy):
    """Read reference masks once to establish the candidates for all backends."""
    frames = []
    with stage(
        "prepare", f"Reading masks and building reference anchors for {len(ids):,} FOVs"
    ) as update:
        eligible = 0
        for i, fid in enumerate(ids, 1):
            planes = reference.read_fov(fid, channels=[], include_masks=True)
            objects, relationships = reference.object_tables(fid)
            frames.append(
                make_anchors(
                    fid,
                    objects,
                    relationships,
                    planes["labels", "nuclei"],
                    planes["labels", "cells"],
                    crop_policy,
                )
            )
            eligible += int(frames[-1].eligible.sum())
            update(f"{i:,}/{len(ids):,} FOVs | {eligible:,} eligible nuclei")
    return pd.concat(frames, ignore_index=True)


def prepare_plan(reference, ids, crop_policy, policy, saved_plan, seed=recipe.SEED):
    """Build or validate the shared selection, including the ineligible audit rows."""
    candidates = reference_anchors(reference, ids, crop_policy)
    if saved_plan is not None:
        plan = reuse_plan(candidates, saved_plan)
        if len(plan) and set(plan.reference_fingerprint) != {reference.fingerprint}:
            raise ValueError("Sampling plan belongs to a different reference")
        return plan, {"reused_plan": True}

    metadata = reference.metadata()
    if policy is None:
        metadata = metadata[["fov_id"]].assign(_all="all")
        policy = SamplingPolicy(max(1, len(candidates)), ("_all",), seed)
        selection = {"uncapped": True}
    else:
        selection = policy.descriptor()
    with stage("prepare", f"Sampling from {len(candidates):,} reference nuclei"):
        plan = sample_anchors(candidates, metadata.loc[metadata.fov_id.isin(ids)], policy)
    plan["reference_fingerprint"] = reference.fingerprint
    return plan, selection


def select_preview(anchors, preview_limit=recipe.PREVIEW_LIMIT, seed=recipe.SEED):
    """Global budget, round-robin strata and FOVs; independent of backend/row order."""
    keys = ["fov_id", "object_id"]
    strata = list(recipe.PREVIEW_STRATA)
    if type(preview_limit) is not int or preview_limit < 1:
        raise ValueError("preview_limit must be a positive integer")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer in [0, 2**32)")
    if anchors.duplicated(keys).any() or anchors[keys + strata].isna().any().any():
        raise ValueError("Duplicate identities or missing preview strata")
    ranked = anchors.copy()
    ranked["_stratum"] = ranked.groupby(strata, observed=True, sort=True).ngroup()
    if ranked["_stratum"].nunique() > preview_limit:
        raise ValueError("Preview budget is too small to cover every stratum")

    # Within each stratum, take one nucleus per FOV before taking a second.
    ranked["_object_rank"] = [
        digest([seed, f, o]) for f, o in ranked[keys].itertuples(index=False, name=None)
    ]
    ranked["_fov_rank"] = [digest([seed, f]) for f in ranked.fov_id]
    ranked = ranked.sort_values(["_object_rank", *keys])
    ranked["_fov_round"] = ranked.groupby(["_stratum", "fov_id"]).cumcount()
    ranked = ranked.sort_values(["_fov_round", "_fov_rank", *keys])
    ranked["_round"] = ranked.groupby("_stratum").cumcount()
    chosen = ranked.sort_values(["_round", "_stratum"]).head(preview_limit)
    return chosen[anchors.columns].sort_values(keys).reset_index(drop=True)
