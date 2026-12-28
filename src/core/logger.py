from __future__ import annotations

import logging
import multiprocessing
import sys
from pathlib import Path

from src.core.paths import PROJECT_ROOT
from src.core.timeutils import utc_today_str

_logger_initialized = False


def setup_logger(
    log_dir: str | Path | None = None,
    file_level: int = logging.DEBUG,
    console_level: int = logging.INFO,
) -> logging.Logger:
    """Configure a multiprocessing-safe logger with file and console handlers."""
    global _logger_initialized

    logger = logging.getLogger("reddit_logger")
    logger.setLevel(logging.DEBUG)

    if multiprocessing.current_process().name == "MainProcess" and not _logger_initialized:
        try:
            raw_dir = Path(log_dir) if log_dir is not None else (PROJECT_ROOT / "data" / "logs")
            log_path_dir = raw_dir if raw_dir.is_absolute() else (PROJECT_ROOT / raw_dir)
            log_path_dir.mkdir(parents=True, exist_ok=True)

            log_file = log_path_dir / f"pipeline_{utc_today_str()}.log"

            file_formatter = logging.Formatter(
                "%(asctime)s | %(levelname)-8s | %(processName)-12s | %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
            console_formatter = logging.Formatter("%(levelname)s: %(message)s")

            try:
                file_handler = logging.FileHandler(log_file, encoding="utf-8")
                file_handler.setFormatter(file_formatter)
                file_handler.setLevel(file_level)
                logger.addHandler(file_handler)
            except Exception as exc:
                print(
                    f"ERROR - MainProcess - Failed to set up file logger at {log_file}: {exc}",
                    file=sys.stderr,
                )

            console_handler = logging.StreamHandler(sys.stdout)
            console_handler.setFormatter(console_formatter)
            console_handler.setLevel(console_level)
            logger.addHandler(console_handler)

            logger.propagate = False
            _logger_initialized = True

            logger.info(
                "Logging configured. File: %s (Level: %s), Console Level: %s",
                log_file,
                logging.getLevelName(file_level),
                logging.getLevelName(console_level),
            )
        except Exception as exc:
            print(f"CRITICAL - MainProcess - Failed to configure logging: {exc}", file=sys.stderr)

    return logger
