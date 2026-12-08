"""A process-local concurrency gate for a saved search provider."""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from threading import Condition
from time import monotonic


class SearchQueueTimeout(TimeoutError):
    """The request spent its per-provider time budget waiting for a slot."""


class SearchConcurrencyGate:
    def __init__(self, limit: int) -> None:
        self._condition = Condition()
        self._limit = limit
        self._active = 0

    def set_limit(self, limit: int) -> None:
        with self._condition:
            if limit != self._limit:
                self._limit = limit
                self._condition.notify_all()

    @contextmanager
    def slot(self, deadline: float) -> Iterator[None]:
        with self._condition:
            while True:
                remaining = deadline - monotonic()
                if remaining <= 0:
                    raise SearchQueueTimeout("等待检索并发空位超时")
                if self._active < self._limit:
                    self._active += 1
                    break
                self._condition.wait(remaining)
        try:
            yield
        finally:
            with self._condition:
                self._active -= 1
                self._condition.notify_all()
