from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from src.core.logger import setup_logger
from src.core.settings import ConfigurationError
from src.pipeline.runner import VALID_STAGES, run_pipeline, validate_run_date
from src.quality.validators import DataQualityError


def _configure_stdio() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for the Medallion pipeline."""
    parser = argparse.ArgumentParser(
        description="Reddit Sentinel Pipeline (Bronze -> Silver -> Gold)."
    )
    parser.add_argument(
        "--stage",
        choices=VALID_STAGES,
        default="all",
        help="Pipeline stage to execute (default: all).",
    )
    parser.add_argument(
        "--date",
        dest="run_date",
        default=None,
        help="Run partition date in YYYY-MM-DD format (defaults to current UTC date).",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Optional path to config.ini.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    _configure_stdio()
    parser = build_parser()
    args = parser.parse_args(argv)

    logger = setup_logger()
    try:
        validated_date = (
            validate_run_date(args.run_date) if args.run_date is not None else None
        )
        run_pipeline(
            stage=args.stage,
            run_date=validated_date,
            config_path=args.config,
            logger=logger,
        )
    except (ConfigurationError, DataQualityError, ValueError) as exc:
        logger.critical("Pipeline failed: %s", exc)
        return 1
    except Exception:
        logger.exception("Unexpected error during pipeline execution.")
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
