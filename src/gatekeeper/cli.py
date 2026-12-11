from __future__ import annotations

import argparse
from pathlib import Path

from gatekeeper.cleaner.api import clean_file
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

    clean = commands.add_parser(
        "clean", help="Run Module 2 (cleaning & transformation) on a CSV dataset."
    )
    clean.add_argument("--input", "-i", type=Path, required=True,
                       help="Path to the raw input CSV file.")
    clean.add_argument("--output-data", "-o", type=Path, default=None,
                       help="Cleaned CSV path (default: paths.cleaned_data).")
    clean.add_argument("--output-log", "-l", type=Path, default=None,
                       help="Cleaning log JSON path (default: paths.cleaning_log).")
    clean.add_argument("--config", "-c", type=Path, default=None,
                       help="Pipeline YAML (default: config/pipeline.yaml).")
    clean.add_argument("--profiling-report", "-p", type=Path, default=None,
                       help="Optional Module 1 profiling_report.json path.")
    clean.add_argument("--no-fuzzy", action="store_true",
                       help="Disable fuzzy duplicate matching (faster on very large tables).")
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point. Returns 0 on success and 1 on a handled error."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "profile":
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

    if args.command == "clean":
        try:
            cleaned_df, log = clean_file(
                args.input,
                args.output_data,
                args.output_log,
                args.config,
                profiling_report_path=args.profiling_report,
                fuzzy_dedup=not args.no_fuzzy,
            )
        except (FileNotFoundError, ValueError) as exc:
            logger.error("%s", exc)
            return 1
        logger.info(
            "Done: %d rows cleaned (quality score: %.2f -> %.2f)",
            len(cleaned_df),
            log["summary"]["score_before"],
            log["summary"]["score_after"],
        )
        return 0

    return 1
