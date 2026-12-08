"""Command-line interface of the Data Gatekeeper pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path

from gatekeeper.profiler.api import profile_file
from gatekeeper.utils.logger import get_logger

logger = get_logger(__name__)


def build_parser() -> argparse.ArgumentParser:
    """Create the top-level argument parser."""
    parser = argparse.ArgumentParser(
        prog="gatekeeper",
        description="Automated data profiling, cleaning and validation pipeline.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    profile = commands.add_parser(
        "profile", help="Run Module 1 (profiling) on a CSV dataset."
    )
    profile.add_argument("--input", "-i", type=Path, required=True,
                         help="Path to the input CSV file.")
    profile.add_argument("--output", "-o", type=Path, default=None,
                         help="Report path (default: paths.profiling_report).")
    profile.add_argument("--config", "-c", type=Path, default=None,
                         help="Pipeline YAML (default: config/pipeline.yaml).")
    profile.add_argument("--plots-dir", type=Path, default=None,
                         help="Folder of the plots (default: plots/ next to the report).")
    profile.add_argument("--no-plots", action="store_true",
                         help="Skip the diagnostic plots (faster on large files).")
    profile.add_argument("--sample-size", type=int, default=10_000,
                         help="Values inspected per column for type inference.")
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point. Returns 0 on success and 1 on a handled error."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.sample_size < 1:
        parser.error("--sample-size must be a positive integer")
    try:
        report = profile_file(
            args.input,
            args.output,
            args.config,
            plots_dir=args.plots_dir,
            make_plots=not args.no_plots,
            sample_size=args.sample_size,
        )
    except (FileNotFoundError, ValueError) as exc:
        logger.error("%s", exc)
        return 1
    logger.info("Done: %d findings", len(report["findings"]))
    return 0
