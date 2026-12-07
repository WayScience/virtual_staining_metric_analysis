"""Command-line entry point for profiling existing OME-Arrow collections."""

import argparse
import sys
from pathlib import Path

from . import recipe
from .progress import stage


def _parser():
    parser = argparse.ArgumentParser(prog="fov-profile", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="Extract profiles and generate previews")
    run.add_argument("--profilers", nargs="+", choices=("cp", "morphem"), default=("morphem", "cp"))
    run.add_argument("--config", help="Project YAML with collection and output paths")
    run.add_argument("--reference", help="Reference collection directory")
    sources = run.add_mutually_exclusive_group()
    sources.add_argument(
        "--variants", nargs="*", help="Explicit collections. Use an empty list for reference only."
    )
    sources.add_argument("--degradations", nargs="+", help="Catalog families, or all")
    run.add_argument("--degradation-root", help="Directory containing the production catalog")
    run.add_argument(
        "--channels", nargs="+", default=recipe.CHANNELS, help="Input channels in measurement order"
    )
    run.add_argument(
        "--output-root", "--output", dest="output", help="Shared profile output directory"
    )
    run.add_argument(
        "--seed", type=int, default=recipe.SEED, help="Reference sampling and preview seed"
    )
    run.add_argument("--workers", type=int, default=1, help="Parallel CP FOVs")
    run.add_argument(
        "--threads-per-worker", type=int, default=1, help="Native compute threads per CP worker"
    )
    run.add_argument("--device", default="cuda", help="MorphEm device, e.g. cuda:0 or cpu")
    run.add_argument("--cache-dir", help="Hugging Face model cache")
    run.add_argument("--local-files-only", action="store_true", help="Use cached MorphEm files")
    run.add_argument(
        "--dry-run", action="store_true", help="Inspect the cohort without extracting profiles"
    )
    run.add_argument("--no-report", action="store_true", help="Stop after extraction")
    report = commands.add_parser("report", help="Preview completed profiles")
    report.add_argument("--run", required=True, help="Shared root or one backend directory")
    report.add_argument("--output", help="Preview destination")
    report.add_argument("--seed", type=int, default=recipe.SEED)
    compare = commands.add_parser("compare", help="Export matched MorphEm distances")
    compare.add_argument("--run", required=True, help="Completed MorphEm directory")
    compare.add_argument("--output", required=True, help="New Parquet file")
    return parser


def _inputs(args):
    from utils.fov_ingestion.collection import MicroscopyCollection

    if (
        args.config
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
    output = Path(args.output or reference.root.parent / "profiling" / "production")
    if args.variants is not None:
        return reference, args.variants, None, output

    from utils.pedcp_workflow import discover_degradation_variants

    families = args.degradations or list(recipe.DEGRADATIONS)
    discovered = discover_degradation_variants(
        reference, args.degradation_root, None if families == ["all"] else families
    )
    variants, labels = [], []
    for level, collection in discovered:
        variants.append(collection)
        labels.append(f"{collection.spec['transform']['name']}/{level}")
    return reference, variants, labels, output


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in ("cp", "morphem"):
        argv = ["run", "--profilers", *argv]
    elif not argv or (argv[0].startswith("-") and argv[0] not in ("-h", "--help")):
        argv.insert(0, "run")
    parser = _parser()
    args = parser.parse_args(argv)
    if args.command == "compare":
        from .compare import write_comparisons

        print(f"Wrote {write_comparisons(args.run, args.output)} matched observations")
        return
    if not 0 <= args.seed < 2**32:
        parser.error("--seed must be between 0 and 4294967295")
    if args.command == "report":
        from .pipeline import report_profiles

        report_profiles(args.run, args.output, seed=args.seed)
        return
    if args.workers < 1 or args.threads_per_worker < 1:
        parser.error("CP workers and thread counts must be positive")
    if len(set(args.profilers)) != len(args.profilers):
        parser.error("select each profiler once")
    if args.degradations and "all" in args.degradations and args.degradations != ["all"]:
        parser.error("use --degradations all by itself")

    from .cp_measure import CPMeasureProfiler
    from .morphem import MorphEmProfiler
    from .pipeline import run
    from .sampling import SamplingPolicy

    with stage("prepare", "Opening reference and variant catalogs"):
        reference, variants, labels, output = _inputs(args)
    backends = {}
    if "morphem" in args.profilers:
        with stage("prepare", f"Resolving MorphEm configuration for {args.device}"):
            backends["morphem"] = MorphEmProfiler(
                device=args.device, cache_dir=args.cache_dir, local_files_only=args.local_files_only
            )
    if "cp" in args.profilers:
        with stage("prepare", "Initializing CP measurement families and feature catalog"):
            backends["cp"] = CPMeasureProfiler()
    result = run(
        reference,
        variants,
        output,
        backends,
        channels=args.channels,
        source_labels=labels,
        sampling_policy=SamplingPolicy(
            recipe.MAX_PER_STRATUM, recipe.STRATA, args.seed, recipe.ALLOCATION
        ),
        workers=args.workers,
        threads_per_worker=args.threads_per_worker,
        dry_run=args.dry_run,
        no_report=args.no_report,
        seed=args.seed,
    )
    if args.dry_run:
        for name, spec in result["profiles"].items():
            print(
                f"{name}: {len(spec['fov_ids'])} FOVs, {len(spec['sources'])} sources, "
                f"{spec['sampling']['n_selected']} selected nuclei"
            )
    else:
        for name, manifest in result.items():
            print(f"{name}: {manifest.n_rows.sum()} observations in {output / name}")
