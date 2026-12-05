import argparse
import json
import sys
from pathlib import Path

from utils.fov_ingestion.collection import MicroscopyCollection

from .crops import CropPolicy
from .morphem import DEFAULT_REVISION, MorphEmProfiler
from .pipeline import DEFAULT_STRATA, run, select_fovs
from .sampling import SamplingPolicy


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    # Keep old backend command spelling as a simple single-backend alias.
    if argv and argv[0] in ("cp", "morphem"):
        argv = ["run", "--profilers", argv[0], *argv[1:]]
    elif not argv or argv[0].startswith("-"):
        argv.insert(0, "run")
    parser = argparse.ArgumentParser(description="Reference-anchored production profiling")
    sub = parser.add_subparsers(dest="command", required=True)
    profile = sub.add_parser("run", help="Extract both backends on one shared reference cohort")
    profile.add_argument(
        "--profilers", nargs="+", choices=["morphem", "cp"], default=["morphem", "cp"]
    )
    profile.add_argument("--config", help="Project YAML; paths resolve relative to that file")
    profile.add_argument("--reference")
    selection = profile.add_mutually_exclusive_group()
    selection.add_argument(
        "--degradations",
        nargs="+",
        default=None,
        help="Production families (default gaussian_blur), or exclusive all",
    )
    selection.add_argument(
        "--variants",
        nargs="*",
        default=None,
        help="Explicit source collections; empty flag: reference only",
    )
    profile.add_argument("--degradation-root")
    profile.add_argument(
        "--output-root",
        "--output",
        dest="output",
        help="Shared root containing sampling_plan.parquet, morphem/ and cp/",
    )
    profile.add_argument("--channels", nargs="+")
    profile.add_argument("--crop-size", type=int, default=128)
    profile.add_argument("--batch-size", type=int, default=128)
    profile.add_argument("--fov-ids-file")
    profile.add_argument("--limit", type=int)
    profile.add_argument("--sample-seed", type=int, default=42)
    profile.add_argument("--dry-run", action="store_true")
    sampling = profile.add_mutually_exclusive_group()
    sampling.add_argument("--max-instances-per-stratum", type=int, default=50)
    sampling.add_argument("--sampling-plan")
    sampling.add_argument("--uncapped", action="store_true")
    profile.add_argument("--strata", nargs="+", default=list(DEFAULT_STRATA))
    profile.add_argument("--instance-seed", type=int, default=42)
    profile.add_argument(
        "--sampling-allocation",
        choices=["fov_balanced", "uniform_instances"],
        default="fov_balanced",
    )
    profile.add_argument("--device", default="cuda", help="MorphEm device only")
    profile.add_argument("--revision", default=DEFAULT_REVISION)
    profile.add_argument("--cache-dir")
    profile.add_argument("--local-files-only", action="store_true")
    profile.add_argument("--compartments", nargs="+", default=["nuclei", "cells"])
    profile.add_argument("--families", nargs="+", help="CP measurement families only")
    profile.add_argument("--texture-scales", nargs="+", type=int, default=[3])
    profile.add_argument("--gray-levels", type=int, default=256)
    profile.add_argument("--no-channel-pairs", action="store_true")
    profile.add_argument("--workers", type=int, default=1, help="CP workers only")
    profile.add_argument("--threads-per-worker", type=int, default=1)
    profile.add_argument("--no-report", action="store_true")
    profile.add_argument("--preview-limit", type=int, default=1000)
    profile.add_argument("--preview-seed", type=int, default=42)
    report_parser = sub.add_parser("report", help="Preview completed profiles; never extract")
    report_parser.add_argument("--run", required=True)
    report_parser.add_argument("--output")
    report_parser.add_argument("--preview-limit", type=int, default=1000)
    report_parser.add_argument("--seed", type=int, default=42)
    compare = sub.add_parser("compare")
    compare.add_argument("--run", required=True)
    compare.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    if args.command == "compare":
        from .compare import write_comparisons

        print(f"Wrote {write_comparisons(args.run, args.output)} matched observations")
        return
    if args.command == "report":
        from .pipeline import report_profiles

        return report_profiles(
            args.run, args.output, preview_limit=args.preview_limit, seed=args.seed
        )
    if len(args.profilers) != len(set(args.profilers)):
        parser.error("--profilers must be distinct")
    families = args.degradations if args.degradations is not None else ["gaussian_blur"]
    if "all" in families:
        if families != ["all"]:
            parser.error("--degradations all cannot be combined with other families")
        families = None
    if (
        args.config is not None
        or args.reference is None
        or (args.variants is None and args.degradation_root is None)
    ):
        from utils.pedcp_workflow import WorkflowPaths
        from utils.project_config import load_project_config

        paths = WorkflowPaths(load_project_config(args.config))
        args.reference = args.reference or paths.reference
        args.degradation_root = args.degradation_root or paths.degradations
        args.output = args.output or paths.profiling
    reference = MicroscopyCollection(args.reference)
    output = args.output or reference.root.parent / "profiling" / "production"
    if args.variants is None:
        from utils.pedcp_workflow import discover_degradation_variants

        discovered = discover_degradation_variants(reference, args.degradation_root, families)
        variants = [collection for _, collection in discovered]
        labels = [
            f"{collection.spec['transform']['name']}/{level}" for level, collection in discovered
        ]
    else:
        variants = [MicroscopyCollection(path) for path in args.variants]
        labels = None
    ids = None
    if args.fov_ids_file:
        ids = [
            line.strip()
            for line in Path(args.fov_ids_file).read_text().splitlines()
            if line.strip()
        ]
    ids = select_fovs([reference, *variants], ids, limit=args.limit, seed=args.sample_seed)
    profilers = {}
    # Fixed canonical order, independent of the order supplied on the command line.
    if "morphem" in args.profilers:
        import torch

        device = torch.device(args.device)
        if device.type == "cuda" and (
            not torch.cuda.is_available()
            or (device.index is not None and device.index >= torch.cuda.device_count())
        ):
            raise ValueError("CUDA requested but unavailable; use --device cpu explicitly")
        profilers["morphem"] = MorphEmProfiler(
            revision=args.revision,
            device=args.device,
            cache_dir=args.cache_dir,
            local_files_only=args.local_files_only,
        )
    if "cp" in args.profilers:
        from .cp_measure import CPMeasureProfiler

        profilers["cp"] = CPMeasureProfiler(
            compartments=args.compartments,
            families=args.families,
            texture_scales=args.texture_scales,
            gray_levels=args.gray_levels,
            include_pairs=not args.no_channel_pairs,
        )
    policy = (
        None
        if args.uncapped
        else SamplingPolicy(
            args.max_instances_per_stratum,
            tuple(args.strata),
            args.instance_seed,
            args.sampling_allocation,
        )
    )
    result = run(
        reference,
        variants,
        output,
        profilers,
        source_labels=labels,
        channels=args.channels,
        fov_ids=ids,
        crop_policy=CropPolicy(args.crop_size),
        sampling_policy=policy,
        sampling_plan=args.sampling_plan,
        batch_size=args.batch_size,
        workers=args.workers,
        threads_per_worker=args.threads_per_worker,
        dry_run=args.dry_run,
        no_report=args.no_report,
        preview_limit=args.preview_limit,
        seed=args.preview_seed,
    )
    if args.dry_run:
        print(json.dumps(result, indent=2))
    else:
        for name, manifest in result.items():
            print(f"{name}:\n{manifest.to_string(index=False)}")
