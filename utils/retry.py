"""Simple retry helper for external API calls."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from typing import TypeVar

logger = logging.getLogger(__name__)

T = TypeVar("T")


def retry_call(
    fn: Callable[[], T],
    *,
    max_attempts: int = 3,
    delay: float = 1.0,
    backoff: float = 2.0,
    label: str = "operation",
) -> T:
    last_exc: Exception | None = None
    wait = delay
    for attempt in range(1, max_attempts + 1):
        try:
            return fn()
        except Exception as exc:
            last_exc = exc
            if attempt == max_attempts:
                break
            logger.warning("%s failed (attempt %d/%d): %s", label, attempt, max_attempts, exc)
            time.sleep(wait)
            wait *= backoff
    raise last_exc  # type: ignore[misc]
