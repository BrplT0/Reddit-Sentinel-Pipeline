from __future__ import annotations

import io
import logging
import os
from collections.abc import Callable

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from dotenv import load_dotenv

from src.core.settings import ModalCredentials, Settings


class ModalExecutionError(RuntimeError):
    """Raised when a Modal serverless GPU scoring call fails."""


class ModalAuthError(ModalExecutionError):
    """Raised on Modal authentication or token errors."""


class ModalTimeoutError(ModalExecutionError):
    """Raised when a Modal GPU function call exceeds its timeout."""


def _serialize_delta_parquet(df: pd.DataFrame, compression: str = "zstd") -> bytes:
    codec = "NONE" if compression.strip().lower() == "none" else compression.strip().upper()
    table = pa.Table.from_pandas(df, preserve_index=False)
    buf = io.BytesIO()
    pq.write_table(table, buf, compression=codec)
    return buf.getvalue()


def _deserialize_scored_parquet(payload: bytes) -> pd.DataFrame:
    if not payload:
        raise ModalExecutionError("Modal returned an empty Parquet payload.")
    return pq.read_table(io.BytesIO(payload)).to_pandas()


def _classify_modal_error(exc: Exception) -> ModalExecutionError:
    exc_name = exc.__class__.__name__.lower()
    err_lower = str(exc).lower()
    if (
        "auth" in exc_name
        or "401" in err_lower
        or "403" in err_lower
        or "unauthenticated" in err_lower
        or "invalid token" in err_lower
        or "token missing" in err_lower
    ):
        return ModalAuthError(f"Modal authentication/authorization failed: {exc}")
    if "timeout" in exc_name or "timed out" in err_lower or "timeout" in err_lower:
        return ModalTimeoutError(f"Modal GPU scoring timed out: {exc}")
    return ModalExecutionError(f"Modal GPU scoring failed: {exc}")


class ModalAutomator:
    """Automates delta-only ZSTD Parquet scoring on ephemeral Modal serverless GPUs."""

    def __init__(
        self,
        logger: logging.Logger,
        *,
        settings: Settings | None = None,
        creds: ModalCredentials | None = None,
        remote_runner: Callable[..., bytes] | None = None,
        chunk_size: int = 25_000,
        show_modal_logs: bool = True,
    ) -> None:
        self.logger = logger
        resolved_settings = settings or Settings.from_ini()
        self.gpu = resolved_settings.modal_gpu
        self.batch_size = resolved_settings.modal_batch_size
        self.timeout_seconds = resolved_settings.modal_timeout_seconds
        self.parquet_compression = resolved_settings.parquet_compression
        self.chunk_size = max(1, int(chunk_size))
        self.show_modal_logs = show_modal_logs

        if creds is None and remote_runner is None:
            load_dotenv(override=False)

        resolved_creds = creds if creds is not None else ModalCredentials.from_env()
        resolved_creds.validate()
        if resolved_creds.token_id:
            os.environ["MODAL_TOKEN_ID"] = resolved_creds.token_id
        if resolved_creds.token_secret:
            os.environ["MODAL_TOKEN_SECRET"] = resolved_creds.token_secret

        self._custom_remote_runner = remote_runner
        self._remote_runner = remote_runner or self._invoke_modal_remote

    def _invoke_modal_remote(
        self,
        parquet_bytes: bytes,
        *,
        model_id: str,
        batch_size: int,
        gpu: str,
        timeout_seconds: int,
    ) -> bytes:
        return self._invoke_modal_chunks(
            [parquet_bytes],
            model_id=model_id,
            batch_size=batch_size,
            gpu=gpu,
            timeout_seconds=timeout_seconds,
        )[0]

    def _invoke_modal_chunks(
        self,
        parquet_chunks: list[bytes],
        *,
        model_id: str,
        batch_size: int,
        gpu: str,
        timeout_seconds: int,
    ) -> list[bytes]:
        import modal

        from src.analyzers.modal_remote_app import app, score_delta_remote

        fn = score_delta_remote.with_options(gpu=gpu, timeout=timeout_seconds)
        if self.show_modal_logs:
            with modal.enable_output():
                with app.run():
                    return [
                        fn.remote(chunk_bytes, model_id=model_id, batch_size=batch_size)
                        for chunk_bytes in parquet_chunks
                    ]
        with app.run():
            return [
                fn.remote(chunk_bytes, model_id=model_id, batch_size=batch_size)
                for chunk_bytes in parquet_chunks
            ]

    def score_delta(
        self,
        delta_df: pd.DataFrame,
        *,
        run_date: str,
        model_id: str,
    ) -> pd.DataFrame:
        """Send ONLY (comment_id, body_clean) Parquet chunks to Modal GPU and return scores."""
        if delta_df.empty:
            raise ValueError("Cannot send an empty delta DataFrame to Modal.")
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

        total_rows = len(payload_df)
        chunks = [
            payload_df.iloc[start : start + self.chunk_size]
            for start in range(0, total_rows, self.chunk_size)
        ]
        self.logger.info(
            "Scoring %d delta rows on Modal GPU (%s, batch_size=%d, chunks=%d, date=%s) "
            "using model '%s'.",
            total_rows,
            self.gpu,
            self.batch_size,
            len(chunks),
            run_date,
            model_id,
        )

        serialized_chunks = [
            _serialize_delta_parquet(chunk_df, compression=self.parquet_compression)
            for chunk_df in chunks
        ]
        response_list: list[bytes] = []
        if self._custom_remote_runner is None and len(serialized_chunks) > 1:
            try:
                response_list = self._invoke_modal_chunks(
                    serialized_chunks,
                    model_id=model_id,
                    batch_size=self.batch_size,
                    gpu=self.gpu,
                    timeout_seconds=self.timeout_seconds,
                )
            except ModalExecutionError:
                raise
            except Exception as exc:
                raise _classify_modal_error(exc) from exc
        else:
            for parquet_bytes in serialized_chunks:
                try:
                    response_list.append(
                        self._remote_runner(
                            parquet_bytes,
                            model_id=model_id,
                            batch_size=self.batch_size,
                            gpu=self.gpu,
                            timeout_seconds=self.timeout_seconds,
                        )
                    )
                except ModalExecutionError:
                    raise
                except Exception as exc:
                    raise _classify_modal_error(exc) from exc

        scored_parts: list[pd.DataFrame] = []
        for idx, response_bytes in enumerate(response_list, start=1):
            part_df = _deserialize_scored_parquet(response_bytes)
            if "comment_id" not in part_df.columns:
                raise ModalExecutionError(
                    f"Modal output chunk {idx}/{len(chunks)} is missing 'comment_id' column."
                )
            scored_parts.append(part_df)

        return pd.concat(scored_parts, ignore_index=True)
