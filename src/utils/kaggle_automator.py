from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd
from dotenv import load_dotenv

from src.analyzers.kaggle_kernel_template import (
    DELTA_INPUT_FILENAME,
    SCORED_OUTPUT_FILENAME,
    render_kaggle_scoring_script,
)
from src.core.paths import DataPaths
from src.core.settings import ConfigurationError, KaggleCredentials, Settings
from src.storage.parquet_io import atomic_write_parquet, read_parquet_file


class KaggleExecutionError(RuntimeError):
    """Raised when a Kaggle dataset or kernel operation fails."""


class KaggleAuthError(KaggleExecutionError):
    """Raised on Kaggle authentication or authorization errors (401/403/invalid token)."""


class KaggleTimeoutError(KaggleExecutionError):
    """Raised when a Kaggle kernel exceeds the configured polling timeout."""


def _authenticate_kaggle_api(creds: KaggleCredentials) -> Any:
    """Lazily import and authenticate the Kaggle SDK without letting SystemExit escape."""
    creds.validate()
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi

        api = KaggleApi()
        api.authenticate()
        return api
    except SystemExit as exc:
        raise KaggleAuthError(
            f"Kaggle SDK rejected credentials during authentication (exit code {exc.code})."
        ) from exc


def _resolve_kaggle_username(creds: KaggleCredentials, api: Any) -> str:
    """Resolve Kaggle username from env or KGAT_ access-token introspection."""
    if creds.username and creds.username.strip():
        return creds.username.strip()

    config_values = getattr(api, "config_values", None)
    if isinstance(config_values, dict):
        introspected = config_values.get("username")
        if isinstance(introspected, str) and introspected.strip():
            return introspected.strip()

    getter = getattr(api, "get_config_value", None)
    if callable(getter):
        try:
            key = getattr(api, "CONFIG_NAME_USER", "username")
            resolved = getter(key)
            if isinstance(resolved, str) and resolved.strip():
                return resolved.strip()
        except Exception:
            pass

    raise ConfigurationError(
        "Could not resolve Kaggle username from KAGGLE_USERNAME or KGAT_ token introspection."
    )


def _extract_http_status(exc: Exception) -> int | None:
    status = getattr(exc, "status", None)
    if isinstance(status, int):
        return status
    response = getattr(exc, "response", None)
    if response is not None:
        code = getattr(response, "status_code", None)
        if isinstance(code, int):
            return code
    return None


def _extract_dataset_response_error(resp: Any) -> str:
    err = str(getattr(resp, "error", "") or "").strip()
    if err:
        return err
    status = str(getattr(resp, "status", "") or "").strip().lower()
    if status == "error":
        return "status=error"
    return ""


def _clear_directory_files(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for child in directory.iterdir():
        if child.is_file():
            child.unlink(missing_ok=True)


class KaggleAutomator:
    """Automates delta-only ZSTD Parquet uploads and bounded GPU scoring on Kaggle."""

    def __init__(
        self,
        logger: logging.Logger,
        config_provider: Callable[..., str] | None = None,
        *,
        settings: Settings | None = None,
        paths: DataPaths | None = None,
        creds: KaggleCredentials | None = None,
        api: Any | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        clock_fn: Callable[[], float] = time.monotonic,
        post_upload_wait_seconds: float = 15.0,
    ) -> None:
        self.logger = logger
        self._sleep = sleep_fn
        self._clock = clock_fn
        self.post_upload_wait_seconds = max(0.0, post_upload_wait_seconds)

        if creds is None and api is None:
            load_dotenv(override=False)

        resolved_settings = settings or Settings.from_ini()
        if config_provider is not None and settings is None:
            self.base_name = str(
                config_provider("kaggle", "dataset_name", fallback="reddit-sentiment-data")
            ).strip()
        else:
            self.base_name = resolved_settings.kaggle_dataset_name

        self.parquet_compression = resolved_settings.parquet_compression
        self.poll_interval_seconds = float(resolved_settings.kaggle_poll_interval_seconds)
        self.timeout_minutes = float(resolved_settings.kaggle_timeout_minutes)

        resolved_creds = creds if creds is not None else KaggleCredentials.from_env()
        self.api = api if api is not None else _authenticate_kaggle_api(resolved_creds)
        self.username = _resolve_kaggle_username(resolved_creds, self.api)

        self.dataset_slug = f"{self.username}/{self.base_name}"
        self.kernel_slug = f"{self.username}/{self.base_name}-analyzer"

        resolved_paths = paths or DataPaths.from_root(resolved_settings.data_dir)
        self.dataset_upload_path = resolved_paths.kaggle_upload_dir
        self.kernel_dir = resolved_paths.kaggle_kernel_dir
        self.result_download_path = resolved_paths.kaggle_download_dir

        self.dataset_upload_path.mkdir(parents=True, exist_ok=True)
        self.kernel_dir.mkdir(parents=True, exist_ok=True)
        self.result_download_path.mkdir(parents=True, exist_ok=True)

    def _get_existing_dataset_version(self) -> int | None:
        try:
            items = self.api.dataset_list(mine=True, search=self.base_name) or []
        except Exception as exc:
            self.logger.warning("Could not list existing Kaggle datasets: %s", exc)
            return None
        for item in items:
            ref = getattr(item, "ref", None)
            if isinstance(ref, str) and ref.strip().lower() == self.dataset_slug.lower():
                raw_ver = getattr(item, "current_version_number", None)
                try:
                    ver = int(raw_ver) if raw_ver is not None else 0
                except (TypeError, ValueError):
                    ver = 0
                return max(ver, 1)
        return None

    def _wait_for_dataset_ready(
        self,
        *,
        prev_version: int | None,
        timeout_seconds: float = 180.0,
        poll_seconds: float = 5.0,
    ) -> None:
        if not callable(getattr(self.api, "dataset_status", None)):
            if self.post_upload_wait_seconds > 0:
                self.logger.info(
                    "Waiting %.0fs for Kaggle dataset propagation.",
                    self.post_upload_wait_seconds,
                )
                self._sleep(self.post_upload_wait_seconds)
            return

        if self.post_upload_wait_seconds > 0:
            self._sleep(min(5.0, self.post_upload_wait_seconds))

        deadline = self._clock() + timeout_seconds
        while True:
            status_text = ""
            current_ver: int | None = None
            try:
                try:
                    raw = self.api.dataset_status(self.dataset_slug, format="json")
                except TypeError:
                    raw = self.api.dataset_status(self.dataset_slug)

                if isinstance(raw, str) and raw.strip().startswith("{"):
                    parsed = json.loads(raw)
                    status_text = str(parsed.get("status", "")).strip().lower()
                    raw_ver = parsed.get("current_version_number")
                    if raw_ver is not None:
                        current_ver = int(raw_ver)
                else:
                    status_text = str(raw).strip().lower()
            except Exception as exc:
                self.logger.debug(
                    "Dataset status check glitch for '%s': %s",
                    self.dataset_slug,
                    exc,
                )

            if status_text == "failed":
                raise KaggleExecutionError(
                    f"Kaggle dataset '{self.dataset_slug}' version processing failed."
                )

            version_updated = (
                prev_version is None or current_ver is None or current_ver > prev_version
            )
            if status_text == "ready" and version_updated:
                if current_ver is not None:
                    self.logger.info(
                        "Kaggle dataset '%s' is ready (version %d).",
                        self.dataset_slug,
                        current_ver,
                    )
                else:
                    self.logger.info("Kaggle dataset '%s' is ready.", self.dataset_slug)
                return

            if self._clock() >= deadline:
                self.logger.warning(
                    "Dataset '%s' readiness wait reached %.0fs (status=%s, version=%s, prev=%s); "
                    "continuing.",
                    self.dataset_slug,
                    timeout_seconds,
                    status_text or "unknown",
                    current_ver,
                    prev_version,
                )
                return

            self.logger.info(
                "Waiting for Kaggle dataset '%s' (status=%s, version=%s, prev=%s)...",
                self.dataset_slug,
                status_text or "pending",
                current_ver,
                prev_version,
            )
            self._sleep(poll_seconds)

    def _fetch_remote_log_tail(self, max_lines: int = 25) -> str:
        try:
            _clear_directory_files(self.result_download_path)
            self.api.kernels_output(self.kernel_slug, path=str(self.result_download_path))
            log_files = sorted(self.result_download_path.glob("*.log"))
            if not log_files:
                return ""
            lines = log_files[0].read_text(encoding="utf-8", errors="replace").splitlines()
            return "\n".join(lines[-max_lines:]).strip()
        except Exception:
            return ""

    def prepare_and_upload_delta(self, delta_df: pd.DataFrame, *, run_date: str) -> Path:
        """Write only (comment_id, body_clean) as ZSTD Parquet and upload to Kaggle."""
        if delta_df.empty:
            raise ValueError("Cannot upload an empty delta DataFrame to Kaggle.")
        required_cols = {"comment_id", "body_clean"}
        missing = sorted(required_cols - set(delta_df.columns))
        if missing:
            raise ValueError(f"Delta DataFrame missing required columns: {', '.join(missing)}")

        payload_df = pd.DataFrame(
            {
                "comment_id": delta_df["comment_id"].astype(str),
                "body_clean": delta_df["body_clean"].fillna("").astype(str),
            }
        )

        _clear_directory_files(self.dataset_upload_path)
        parquet_path = self.dataset_upload_path / DELTA_INPUT_FILENAME
        atomic_write_parquet(payload_df, parquet_path, compression=self.parquet_compression)

        display_title = f"{self.base_name.replace('-', ' ').title()}"
        metadata = {
            "title": display_title,
            "id": self.dataset_slug,
            "licenses": [{"name": "CC0-1.0"}],
        }
        meta_path = self.dataset_upload_path / "dataset-metadata.json"
        meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

        notes = f"Delta update {run_date} ({len(payload_df)} rows)"
        prev_version = self._get_existing_dataset_version()
        if prev_version is not None:
            self.logger.info(
                "Updating existing Kaggle dataset '%s' (prev_version=%d) with %d delta rows.",
                self.dataset_slug,
                prev_version,
                len(payload_df),
            )
            resp = self.api.dataset_create_version(
                folder=str(self.dataset_upload_path),
                version_notes=notes,
                convert_to_csv=False,
                dir_mode="zip",
            )
            ver_err = _extract_dataset_response_error(resp)
            if ver_err:
                raise KaggleExecutionError(
                    f"Kaggle dataset version upload failed for '{self.dataset_slug}': {ver_err}"
                )
        else:
            try:
                self.logger.info(
                    "Creating Kaggle dataset '%s' with %d delta rows.",
                    self.dataset_slug,
                    len(payload_df),
                )
                resp = self.api.dataset_create_new(
                    folder=str(self.dataset_upload_path),
                    convert_to_csv=False,
                    dir_mode="zip",
                )
                create_err = _extract_dataset_response_error(resp)
                if create_err:
                    if "already exists" in create_err.lower():
                        self.logger.info(
                            "Dataset '%s' already exists; creating new version instead.",
                            self.dataset_slug,
                        )
                        ver_resp = self.api.dataset_create_version(
                            folder=str(self.dataset_upload_path),
                            version_notes=notes,
                            convert_to_csv=False,
                            dir_mode="zip",
                        )
                        ver_err = _extract_dataset_response_error(ver_resp)
                        if ver_err:
                            raise KaggleExecutionError(
                                f"Kaggle dataset version upload failed for '{self.dataset_slug}': "
                                f"{ver_err}"
                            )
                    else:
                        raise KaggleExecutionError(
                            f"Kaggle dataset creation failed for '{self.dataset_slug}': "
                            f"{create_err}"
                        )
            except KaggleExecutionError:
                raise
            except Exception as exc:
                if "already exists" in str(exc).lower() or _extract_http_status(exc) == 409:
                    self.logger.info(
                        "Dataset '%s' already exists; creating new version instead.",
                        self.dataset_slug,
                    )
                    ver_resp = self.api.dataset_create_version(
                        folder=str(self.dataset_upload_path),
                        version_notes=notes,
                        convert_to_csv=False,
                        dir_mode="zip",
                    )
                    ver_err = _extract_dataset_response_error(ver_resp)
                    if ver_err:
                        raise KaggleExecutionError(
                            f"Kaggle dataset version upload failed for '{self.dataset_slug}': "
                            f"{ver_err}"
                        ) from exc
                else:
                    raise

        self._wait_for_dataset_ready(prev_version=prev_version)

        return parquet_path

    def push_and_run_kernel(self, *, model_id: str) -> Path:
        """Render the GPU scoring script and push the private Kaggle kernel."""
        _clear_directory_files(self.kernel_dir)
        script_path = self.kernel_dir / "analysis_script.py"
        script_content = render_kaggle_scoring_script(
            model_id=model_id,
            input_filename=DELTA_INPUT_FILENAME,
            output_filename=SCORED_OUTPUT_FILENAME,
        )
        script_path.write_text(script_content, encoding="utf-8")

        kernel_meta = {
            "id": self.kernel_slug,
            "title": f"{self.base_name} Analyzer",
            "code_file": "analysis_script.py",
            "language": "python",
            "kernel_type": "script",
            "is_private": "true",
            "enable_gpu": "true",
            "enable_internet": "true",
            "dataset_sources": [self.dataset_slug],
            "competition_sources": [],
            "kernel_sources": [],
        }
        meta_path = self.kernel_dir / "kernel-metadata.json"
        meta_path.write_text(json.dumps(kernel_meta, indent=2), encoding="utf-8")

        self.logger.info(
            "Pushing Kaggle GPU kernel '%s' using model '%s'.",
            self.kernel_slug,
            model_id,
        )
        max_push_attempts = 3
        for attempt in range(1, max_push_attempts + 1):
            resp = self.api.kernels_push(str(self.kernel_dir))
            err_msg = str(getattr(resp, "error", "") or "").strip()
            invalid_sources = list(getattr(resp, "invalid_dataset_sources", None) or [])

            if not err_msg and not invalid_sources:
                version_num = getattr(resp, "version_number", 0)
                if version_num:
                    self.logger.info(
                        "Kaggle kernel '%s' pushed (version %s).",
                        self.kernel_slug,
                        version_num,
                    )
                if self.post_upload_wait_seconds > 0:
                    self._sleep(min(5.0, self.post_upload_wait_seconds))
                return script_path

            is_dataset_propagation = bool(invalid_sources) or (
                "dataset" in err_msg.lower()
                and ("invalid" in err_msg.lower() or "not found" in err_msg.lower())
            )
            if attempt < max_push_attempts and is_dataset_propagation:
                wait_s = 10.0 if self.post_upload_wait_seconds > 0 else 0.0
                self.logger.warning(
                    "Kaggle kernel dataset index still propagating (attempt %d/%d, "
                    "invalid_sources=%s, error=%s); retrying in %.0fs.",
                    attempt,
                    max_push_attempts,
                    invalid_sources,
                    err_msg or "none",
                    wait_s,
                )
                if wait_s > 0:
                    self._sleep(wait_s)
                continue

            raise KaggleExecutionError(
                f"Kaggle kernel push rejected for '{self.kernel_slug}': "
                f"error={err_msg or 'none'}, invalid_dataset_sources={invalid_sources}"
            )

        return script_path

    def wait_for_completion(self, *, max_transient_errors: int = 5) -> None:
        """Poll Kaggle kernel status with timeout and error classification."""
        deadline = self._clock() + (self.timeout_minutes * 60.0)
        consecutive_errors = 0

        self.logger.info(
            "Polling Kaggle kernel '%s' (timeout=%.0f min, interval=%.0fs).",
            self.kernel_slug,
            self.timeout_minutes,
            self.poll_interval_seconds,
        )

        while True:
            try:
                response = self.api.kernels_status(self.kernel_slug)
                consecutive_errors = 0
                raw_status = getattr(response, "status", None)
                status_text = str(raw_status if raw_status is not None else response).lower()

                if "complete" in status_text:
                    self.logger.info("Kaggle kernel '%s' completed.", self.kernel_slug)
                    return

                if "error" in status_text or "cancel" in status_text:
                    failure_msg = str(
                        getattr(response, "failure_message", None)
                        or getattr(response, "failureMessage", None)
                        or ""
                    ).strip()
                    log_tail = self._fetch_remote_log_tail()
                    details = [f"status={status_text}"]
                    if failure_msg:
                        details.append(f"failure_message={failure_msg}")
                    if log_tail:
                        details.append(f"log_tail:\n{log_tail}")
                    raise KaggleExecutionError(
                        f"Kaggle kernel '{self.kernel_slug}' failed ({', '.join(details)})"
                    )

                self.logger.info("Kaggle kernel status: %s", status_text)
            except KaggleExecutionError:
                raise
            except Exception as exc:
                status_code = _extract_http_status(exc)
                err_lower = str(exc).lower()
                if (
                    status_code in (401, 403)
                    or "401" in err_lower
                    or "403" in err_lower
                    or "unauthorized" in err_lower
                    or "forbidden" in err_lower
                ):
                    raise KaggleAuthError(
                        f"Kaggle authentication/authorization failed: {exc}"
                    ) from exc
                if status_code == 404 or "404" in err_lower or "not found" in err_lower:
                    raise KaggleExecutionError(
                        f"Kaggle kernel '{self.kernel_slug}' not found: {exc}"
                    ) from exc

                consecutive_errors += 1
                self.logger.warning(
                    "Transient Kaggle status error (%d/%d): %s",
                    consecutive_errors,
                    max_transient_errors,
                    exc,
                )
                if consecutive_errors > max_transient_errors:
                    raise KaggleExecutionError(
                        f"Exceeded max transient Kaggle status errors ({max_transient_errors}): "
                        f"{exc}"
                    ) from exc

            remaining = deadline - self._clock()
            if remaining <= 0:
                raise KaggleTimeoutError(
                    f"Timed out waiting for Kaggle kernel '{self.kernel_slug}' "
                    f"after {self.timeout_minutes:.0f} minutes."
                )
            self._sleep(min(self.poll_interval_seconds, remaining))

    def download_scored_delta(self) -> pd.DataFrame:
        """Download and load scored_delta.parquet from the finished Kaggle kernel."""
        _clear_directory_files(self.result_download_path)
        self.logger.info("Downloading Kaggle output for '%s'.", self.kernel_slug)
        self.api.kernels_output(self.kernel_slug, path=str(self.result_download_path))

        result_path = self.result_download_path / SCORED_OUTPUT_FILENAME
        if not result_path.exists():
            raise KaggleExecutionError(
                f"Expected Kaggle output file '{SCORED_OUTPUT_FILENAME}' not found "
                f"in {self.result_download_path}."
            )

        df = read_parquet_file(result_path)
        if "comment_id" not in df.columns:
            raise KaggleExecutionError(
                f"Kaggle output '{SCORED_OUTPUT_FILENAME}' is missing 'comment_id' column."
            )
        return df

    def score_delta(
        self,
        delta_df: pd.DataFrame,
        *,
        run_date: str,
        model_id: str,
    ) -> pd.DataFrame:
        """Run full delta scoring cycle on Kaggle GPU: upload -> push -> poll -> download."""
        self.prepare_and_upload_delta(delta_df, run_date=run_date)
        self.push_and_run_kernel(model_id=model_id)
        self.wait_for_completion()
        return self.download_scored_delta()
