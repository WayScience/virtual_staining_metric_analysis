"""Extract paired profiles or rebuild pooled UMAPs from completed runs."""

import argparse
from pathlib import Path

from . import recipe
from .progress import stage


def main(argv=None):
    parser = argparse.ArgumentParser(prog="fov-profile", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="Extract and embed profiles")
    run.add_argument("--profilers", nargs="+", choices=("cp", "morphem"), default=["morphem", "cp"])
    run.add_argument("--config")
    run.add_argument("--reference")
    sources = run.add_mutually_exclusive_group()
    sources.add_argument("--variants", nargs="*", help="Use an empty list for reference alone")
    sources.add_argument("--degradations", nargs="+")
    run.add_argument("--degradation-root")
    run.add_argument("--channels", nargs="+", default=recipe.CHANNELS)
    run.add_argument("--output-root", "--output", dest="output", type=Path)
    run.add_argument("--workers", type=int, help="Parallel CP FOVs (default: config pedcp.workers)")
    run.add_argument("--threads-per-worker", type=int, default=1)
    run.add_argument("--device", default="cuda")
    run.add_argument("--cache-dir")
    run.add_argument("--local-files-only", action="store_true")
    run.add_argument("--dry-run", action="store_true")
    run.add_argument("--no-report", action="store_true")
    report = commands.add_parser(
        "report", help="Clean saved profiles and fit channel-specific UMAPs"
    )
    report.add_argument("--run", required=True, type=Path)
    report.add_argument("--output", type=Path)
    report.add_argument(
        "--groups", nargs="+", help="Selected groups, e.g. nuclei/IllumDNA or IllumDNA"
    )
    report.add_argument(
        "--no-embed", action="store_true", help="Save cleaned profiles/QC without PCA/UMAP"
    )
    replot = commands.add_parser("replot", help="Redraw UMAP plots from saved coordinates")
    replot.add_argument("--run", required=True, type=Path, help="Run or backend directory")
    for command in (run, report):
        command.add_argument("--seed", type=int, default=recipe.SEED)
    args = parser.parse_args(argv)
    if args.command == "replot":
        from .replot import replot_profiles

        try:
            replot_profiles(args.run)
        except ValueError as exc:
            replot.error(str(exc))
        return
    if not 0 <= args.seed < 2**32:
        parser.error("Invalid seed")
    from .report import report_profiles

    if args.command == "report":
        report_profiles(
            args.run, args.output, args.seed, groups=args.groups, no_embed=args.no_embed
        )
        return
    if (args.workers is not None and args.workers < 1) or args.threads_per_worker < 1:
        parser.error("Worker and thread counts must be positive")
    if len(set(args.profilers)) != len(args.profilers):
        parser.error("Select each profiler once")
    from .runner import extract

    with stage("prepare", "Opening reference and variant catalogs"):
        collections, labels = inputs(args)
    extract(args, collections, labels)
    if not args.no_report and not args.dry_run:
        for name in args.profilers:
            report_profiles(args.output / name, None, args.seed)


def inputs(args):
    from utils.fov_ingestion.collection import MicroscopyCollection

    needs_paths = (
        args.config or not args.reference or (args.variants is None and not args.degradation_root)
    )
    if needs_paths or args.workers is None:
        from utils.pedcp_workflow import WorkflowPaths
        from utils.project_config import load_project_config

        paths = WorkflowPaths(load_project_config(args.config))
        if args.workers is None:
            args.workers = paths.config.workers
    if needs_paths:
        args.reference = args.reference or paths.reference
        args.degradation_root = args.degradation_root or paths.degradations
        args.output = args.output or Path(paths.profiling)
    ref = MicroscopyCollection(args.reference)
    args.output = (args.output or ref.root.parent / "profiling" / "production").resolve()
    collections, labels = [ref], ["Reference"]
    if args.variants is not None:
        for path in args.variants:
            source = MicroscopyCollection(path)
            collections.append(source)
            labels.append(
                source.spec.get("label") or source.spec.get("variant_id") or source.root.name
            )
    else:
        from utils.pedcp_workflow import discover_degradation_variants

        families = args.degradations or list(recipe.DEGRADATIONS)
        requested = None if families == ["all"] else families
        for level, source in discover_degradation_variants(ref, args.degradation_root, requested):
            collections.append(source)
            labels.append(f"{source.spec['transform']['name']}/{level}")
    return collections, labels
