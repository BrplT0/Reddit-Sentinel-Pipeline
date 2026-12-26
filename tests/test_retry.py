import logging

import pytest
from prawcore.exceptions import Forbidden, NotFound, Redirect, ServerError, TooManyRequests

from src.core.retry import call_with_retry, extract_retry_after, is_retryable_reddit_error


class _FakeResponse:
    def __init__(self, status_code: int, headers: dict[str, str] | None = None) -> None:
        self.status_code = status_code
        self.headers = headers or {}
        self.text = f"HTTP {status_code}"


def test_retries_too_many_requests_honoring_retry_after_header():
    logger = logging.getLogger("test_retry")
    sleeps: list[float] = []
    attempts = {"count": 0}

    def flaky() -> str:
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise TooManyRequests(_FakeResponse(429, {"Retry-After": "12"}))
        return "ok"

    result = call_with_retry(
        flaky,
        logger=logger,
        operation_name="test_429",
        max_retries=2,
        base_delay=5.0,
        sleep_fn=sleeps.append,
        jitter_fn=lambda: 0.0,
    )
    assert result == "ok"
    assert attempts["count"] == 2
    assert sleeps == [12.0]


def test_extract_retry_after_prefers_sleep_time():
    exc = TooManyRequests(_FakeResponse(429, {"Retry-After": "99"}))
    exc.sleep_time = 7.5
    assert extract_retry_after(exc) == 7.5


def test_retries_server_error_with_exponential_backoff():
    logger = logging.getLogger("test_retry")
    sleeps: list[float] = []
    attempts = {"count": 0}

    def flaky() -> str:
        attempts["count"] += 1
        if attempts["count"] <= 2:
            raise ServerError(_FakeResponse(503))
        return "recovered"

    result = call_with_retry(
        flaky,
        logger=logger,
        operation_name="test_503",
        max_retries=3,
        base_delay=5.0,
        sleep_fn=sleeps.append,
        jitter_fn=lambda: 0.0,
    )
    assert result == "recovered"
    assert sleeps == [5.0, 10.0]


@pytest.mark.parametrize(
    "exc",
    [
        NotFound(_FakeResponse(404)),
        Redirect(_FakeResponse(302, {"location": "https://www.reddit.com/r/other"})),
        Forbidden(_FakeResponse(403)),
    ],
)
def test_does_not_retry_non_retryable_errors(exc):
    logger = logging.getLogger("test_retry")
    sleeps: list[float] = []
    assert not is_retryable_reddit_error(exc)

    def fail_immediately() -> None:
        raise exc

    with pytest.raises(type(exc)):
        call_with_retry(
            fail_immediately,
            logger=logger,
            operation_name="test_non_retry",
            max_retries=3,
            sleep_fn=sleeps.append,
            jitter_fn=lambda: 0.0,
        )
    assert sleeps == []


def test_reraises_when_max_retries_exceeded():
    logger = logging.getLogger("test_retry")
    sleeps: list[float] = []

    def always_429() -> None:
        raise TooManyRequests(_FakeResponse(429, {"Retry-After": "2"}))

    with pytest.raises(TooManyRequests):
        call_with_retry(
            always_429,
            logger=logger,
            operation_name="test_exhaust",
            max_retries=2,
            sleep_fn=sleeps.append,
            jitter_fn=lambda: 0.0,
        )
    assert sleeps == [2.0, 2.0]
