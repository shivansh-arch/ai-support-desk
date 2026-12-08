"""Protection for a public demo: per-client rate limits and a daily cap on LLM calls,
so a stranger can't burn through your free API quota overnight."""
from __future__ import annotations

import threading
import time
from collections import OrderedDict, defaultdict, deque
from datetime import date, datetime, timezone
from typing import Callable


class BudgetExceeded(RuntimeError):
    """Raised instead of calling the LLM once today's call budget is spent."""


class RateLimiter:
    """Sliding window: at most max_requests per key (client IP) in any window_seconds."""

    def __init__(self, max_requests: int, window_seconds: float = 60.0,
                 clock: Callable[[], float] = time.monotonic):
        self.max_requests = max_requests
        self.window = window_seconds
        self.clock = clock
        self._hits: dict[str, deque] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, key: str) -> bool:
        now = self.clock()
        with self._lock:
            if len(self._hits) > 10_000:  # forget idle clients so memory stays bounded
                self._hits = defaultdict(deque, {k: q for k, q in self._hits.items()
                                                 if q and now - q[-1] < self.window})
            hits = self._hits[key]
            while hits and now - hits[0] >= self.window:
                hits.popleft()
            if len(hits) >= self.max_requests:
                return False
            hits.append(now)
            return True


class LRUCache:
    """Small thread-safe least-recently-used cache. Repeat questions cost zero LLM calls."""

    def __init__(self, max_items: int = 256):
        self.max_items = max_items
        self._items: OrderedDict = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key):
        with self._lock:
            if key not in self._items:
                return None
            self._items.move_to_end(key)
            return self._items[key]

    def put(self, key, value) -> None:
        with self._lock:
            self._items[key] = value
            self._items.move_to_end(key)
            while len(self._items) > self.max_items:
                self._items.popitem(last=False)


class BudgetedModel:
    """Wraps a ChatModel and refuses to call it more than max_calls_per_day times per UTC day."""

    def __init__(self, model, max_calls_per_day: int, today: Callable[[], date] | None = None):
        self.model = model
        self.max_calls_per_day = max_calls_per_day
        self._today = today or (lambda: datetime.now(timezone.utc).date())
        self._day: date | None = None
        self._used = 0
        self._lock = threading.Lock()

    def chat(self, messages, tools=None):
        with self._lock:
            day = self._today()
            if day != self._day:
                self._day, self._used = day, 0
            if self._used >= self.max_calls_per_day:
                raise BudgetExceeded(f"Daily budget of {self.max_calls_per_day} LLM calls is used up.")
            self._used += 1
        return self.model.chat(messages, tools)
