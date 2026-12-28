import json
import logging
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from src.analyzers.kaggle_kernel_template import DELTA_INPUT_FILENAME, SCORED_OUTPUT_FILENAME
from src.core.paths import DataPaths
from src.core.settings import ConfigurationError, KaggleCredentials, Settings
from src.storage.parquet_io import atomic_write_parquet, read_parquet_file
from src.utils.kaggle_automator import (
    KaggleAuthError,
    KaggleAutomator,
    KaggleExecutionError,
    KaggleTimeoutError,
)


class FakeKaggleApi:
    def __init__(
        self,
        *,
        existing_refs: list[str] | None = None,
        statuses: list[object] | None = None,
        username: str | None = "demo_user",
    ):
        self.config_values = {"username": username} if username else {}
        self.existing_refs = existing_refs or []
        self.statuses = list(statuses or ["COMPLETE"])
        self.created_new = 0
        self.created_version = 0
        self.pushed_dirs: list[str] = []
        self.output_df: pd.DataFrame | None = None

    def dataset_list(self, mine: bool = True, search: str = ""):
        return [SimpleNamespace(ref=ref) for ref in self.existing_refs]

    def dataset_create_new(self, folder: str, convert_to_csv: bool = False, dir_mode: str = "zip"):
        assert convert_to_csv is False
        self.created_new += 1

    def dataset_create_version(
        self,
        folder: str,
        version_notes: str,
        convert_to_csv: bool = False,
        dir_mode: str = "zip",
    ):
        assert convert_to_csv is False
        self.created_version += 1

    def kernels_push(self, folder: str):
        self.pushed_dirs.append(folder)

    def kernels_status(self, slug: str):
        item = self.statuses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    def kernels_output(self, slug: str, path: str):
        if self.output_df is not None:
            atomic_write_parquet(
                self.output_df,
                Path(path) / SCORED_OUTPUT_FILENAME,
                compression="zstd",
            )


def _make_automator(
    tmp_path: Path,
    api: FakeKaggleApi,
    *,
    creds: KaggleCredentials | None = None,
    timeout_minutes: int = 2,
    poll_interval_seconds: int = 10,
    clock_fn=None,
):
    settings = Settings(
        kaggle_dataset_name="reddit-sentiment-data",
        kaggle_timeout_minutes=timeout_minutes,
        kaggle_poll_interval_seconds=poll_interval_seconds,
    )
    paths = DataPaths.from_root("data", project_root=tmp_path)
    return KaggleAutomator(
        logger=logging.getLogger("test_kaggle"),
        settings=settings,
        paths=paths,
        creds=creds or KaggleCredentials(api_token="KGAT_test_token"),
        api=api,
        sleep_fn=lambda _: None,
        clock_fn=clock_fn or (lambda: 0.0),
        post_upload_wait_seconds=0.0,
    )


def test_kgat_token_resolves_username_from_api_introspection(tmp_path: Path):
    api = FakeKaggleApi(username="introspected_user")
    automator = _make_automator(tmp_path, api)
    assert automator.username == "introspected_user"
    assert automator.dataset_slug == "introspected_user/reddit-sentiment-data"

    api_no_user = FakeKaggleApi(username=None)
    with pytest.raises(ConfigurationError):
        _make_automator(tmp_path, api_no_user)


def test_delta_upload_writes_only_comment_id_and_body_clean_parquet(tmp_path: Path):
    api = FakeKaggleApi(existing_refs=["demo_user/reddit-sentiment-data"])
    automator = _make_automator(tmp_path, api)

    df = pd.DataFrame(
        {
            "comment_id": ["c1", "c2"],
            "body_clean": ["Hello world!", "Harika bir gün! 😊"],
            "author": ["secret_user", "other_user"],
            "subreddit": ["turkey", "france"],
        }
    )
    parquet_path = automator.prepare_and_upload_delta(df, run_date="2026-12-27")

    assert parquet_path.name == DELTA_INPUT_FILENAME
    assert api.created_version == 1
    assert api.created_new == 0

    uploaded = read_parquet_file(parquet_path)
    assert list(uploaded.columns) == ["comment_id", "body_clean"]
    assert not list(automator.dataset_upload_path.glob("*.csv"))

    meta = json.loads((automator.dataset_upload_path / "dataset-metadata.json").read_text())
    assert meta["id"] == "demo_user/reddit-sentiment-data"


def test_delta_upload_creates_new_dataset_when_missing(tmp_path: Path):
    api = FakeKaggleApi(existing_refs=[])
    automator = _make_automator(tmp_path, api)
    df = pd.DataFrame({"comment_id": ["c1"], "body_clean": ["Hello world!"]})
    automator.prepare_and_upload_delta(df, run_date="2026-12-27")
    assert api.created_new == 1
    assert api.created_version == 0


def test_poll_and_score_delta_recovers_from_transient_error(tmp_path: Path):
    api = FakeKaggleApi(
        existing_refs=["demo_user/reddit-sentiment-data"],
        statuses=[
            "QUEUED",
            RuntimeError("temporary socket timeout"),
            SimpleNamespace(status="KERNELWORKERSTATUS.RUNNING"),
            SimpleNamespace(status="KERNELWORKERSTATUS.COMPLETE"),
        ],
    )
    api.output_df = pd.DataFrame(
        {
            "comment_id": ["c1"],
            "sentiment_label": ["POSITIVE"],
            "sentiment_score": [0.91],
            "polarity": [1.0],
            "weighted_sentiment": [0.91],
            "model_name": ["cardiffnlp/twitter-xlm-roberta-base-sentiment-multilingual"],
        }
    )
    automator = _make_automator(tmp_path, api)
    delta_df = pd.DataFrame({"comment_id": ["c1"], "body_clean": ["Awesome result!"]})

    result = automator.score_delta(
        delta_df,
        run_date="2026-12-27",
        model_id="cardiffnlp/twitter-xlm-roberta-base-sentiment-multilingual",
    )
    assert len(result) == 1
    assert result.loc[0, "comment_id"] == "c1"
    assert len(api.pushed_dirs) == 1


def test_poll_classifies_error_auth_and_timeout(tmp_path: Path):
    err_api = FakeKaggleApi(statuses=["KERNELWORKERSTATUS.ERROR"])
    with pytest.raises(KaggleExecutionError):
        _make_automator(tmp_path, err_api).wait_for_completion()

    auth_exc = RuntimeError("401 Unauthorized")
    auth_api = FakeKaggleApi(statuses=[auth_exc])
    with pytest.raises(KaggleAuthError):
        _make_automator(tmp_path, auth_api).wait_for_completion()

    ticks = iter([0.0, 61.0, 125.0])
    timeout_api = FakeKaggleApi(statuses=["RUNNING", "RUNNING", "RUNNING"])
    with pytest.raises(KaggleTimeoutError):
        _make_automator(
            tmp_path,
            timeout_api,
            timeout_minutes=2,
            poll_interval_seconds=60,
            clock_fn=lambda: next(ticks),
        ).wait_for_completion()


def test_wait_for_dataset_ready_and_kernel_failure_diagnostics(tmp_path: Path):
    class ReadyAwareFakeApi(FakeKaggleApi):
        def __init__(self):
            super().__init__(
                existing_refs=["demo_user/reddit-sentiment-data"],
                statuses=[
                    SimpleNamespace(
                        status="KERNELWORKERSTATUS.ERROR",
                        failure_message="OOM in remote script",
                    )
                ],
            )
            self.dataset_status_calls = [
                json.dumps({"status": "blobs_received", "current_version_number": 1}),
                json.dumps({"status": "ready", "current_version_number": 1}),
                json.dumps({"status": "ready", "current_version_number": 2}),
            ]

        def dataset_list(self, mine: bool = True, search: str = ""):
            return [
                SimpleNamespace(ref=ref, current_version_number=1)
                for ref in self.existing_refs
            ]

        def dataset_status(self, dataset: str, format: str | None = None):
            return self.dataset_status_calls.pop(0)

        def kernels_output(self, slug: str, path: str):
            (Path(path) / "reddit-sentiment-data-analyzer.log").write_text(
                "line1\nline2\nFATAL: remote boom\n",
                encoding="utf-8",
            )

    api = ReadyAwareFakeApi()
    automator = _make_automator(tmp_path, api)
    df = pd.DataFrame({"comment_id": ["c1"], "body_clean": ["Hello world!"]})
    automator.prepare_and_upload_delta(df, run_date="2026-12-27")
    assert api.created_version == 1
    assert api.dataset_status_calls == []

    with pytest.raises(KaggleExecutionError) as exc_info:
        automator.wait_for_completion()
    msg = str(exc_info.value)
    assert "OOM in remote script" in msg
    assert "FATAL: remote boom" in msg


def test_dataset_create_new_http200_already_exists_falls_back_to_version(tmp_path: Path):
    class ExistingRespFakeApi(FakeKaggleApi):
        def dataset_create_new(
            self,
            folder: str,
            convert_to_csv: bool = False,
            dir_mode: str = "zip",
        ):
            self.created_new += 1
            return SimpleNamespace(error="Dataset already exists", status="error")

    api = ExistingRespFakeApi(existing_refs=[])
    automator = _make_automator(tmp_path, api)
    df = pd.DataFrame({"comment_id": ["c1"], "body_clean": ["Hello world!"]})
    automator.prepare_and_upload_delta(df, run_date="2026-12-27")
    assert api.created_new == 1
    assert api.created_version == 1


def test_kernels_push_retries_invalid_dataset_source_and_fails_on_permanent_error(tmp_path: Path):
    class PushRespFakeApi(FakeKaggleApi):
        def __init__(self, responses):
            super().__init__(existing_refs=["demo_user/reddit-sentiment-data"])
            self._responses = list(responses)

        def kernels_push(self, folder: str):
            self.pushed_dirs.append(folder)
            return self._responses.pop(0)

    retry_api = PushRespFakeApi(
        [
            SimpleNamespace(
                error="",
                invalid_dataset_sources=["demo_user/reddit-sentiment-data"],
                version_number=0,
            ),
            SimpleNamespace(error="", invalid_dataset_sources=[], version_number=2),
        ]
    )
    automator = _make_automator(tmp_path, retry_api)
    automator.push_and_run_kernel(
        model_id="cardiffnlp/twitter-xlm-roberta-base-sentiment-multilingual"
    )
    assert len(retry_api.pushed_dirs) == 2

    perm_api = PushRespFakeApi(
        [
            SimpleNamespace(
                error="Phone verification required for GPU",
                invalid_dataset_sources=[],
                version_number=0,
            )
        ]
    )
    with pytest.raises(KaggleExecutionError, match="Phone verification required for GPU"):
        _make_automator(tmp_path, perm_api).push_and_run_kernel(
            model_id="cardiffnlp/twitter-xlm-roberta-base-sentiment-multilingual"
        )
    assert len(perm_api.pushed_dirs) == 1
