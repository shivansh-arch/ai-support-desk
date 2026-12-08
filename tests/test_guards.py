import datetime as dt

import pytest

from app.guards import BudgetedModel, BudgetExceeded, RateLimiter
from tests.fakes import ScriptedModel, text_reply


class FakeClock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def test_rate_limiter_blocks_after_the_limit_and_recovers_after_the_window():
    clock = FakeClock()
    limiter = RateLimiter(max_requests=3, window_seconds=60, clock=clock)

    assert [limiter.allow("1.2.3.4") for _ in range(4)] == [True, True, True, False]
    clock.now += 61
    assert limiter.allow("1.2.3.4") is True


def test_rate_limiter_counts_each_client_separately():
    limiter = RateLimiter(max_requests=1, window_seconds=60, clock=FakeClock())
    assert limiter.allow("a") is True
    assert limiter.allow("b") is True
    assert limiter.allow("a") is False


def test_budget_stops_calling_the_model_once_the_daily_limit_is_used():
    inner = ScriptedModel([text_reply("one"), text_reply("two"), text_reply("three")])
    model = BudgetedModel(inner, max_calls_per_day=2, today=lambda: dt.date(2026, 12, 8))

    model.chat([{"role": "user", "content": "q"}])
    model.chat([{"role": "user", "content": "q"}])
    with pytest.raises(BudgetExceeded):
        model.chat([{"role": "user", "content": "q"}])

    assert len(inner.requests) == 2


def test_budget_resets_on_a_new_day():
    day = {"value": dt.date(2026, 12, 8)}
    inner = ScriptedModel([text_reply("one"), text_reply("two")])
    model = BudgetedModel(inner, max_calls_per_day=1, today=lambda: day["value"])

    model.chat([{"role": "user", "content": "q"}])
    day["value"] = dt.date(2026, 12, 9)

    assert model.chat([{"role": "user", "content": "q"}]).content == "two"
