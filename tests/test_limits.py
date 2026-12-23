"""Daily limits: per visitor and for everyone, keyed by a daily-salted hash, never a raw IP."""
import json
import logging
import types
from datetime import date, timedelta

import pytest

from app.limits import EVERYONE, VISITOR, DailyLimits, GuardedLimits, MemoryStore, client_address

DAY = date(2026, 11, 27)


def request(client_host, forwarded=None):
    headers = {"x-forwarded-for": forwarded} if forwarded else {}
    return types.SimpleNamespace(headers=headers, client=types.SimpleNamespace(host=client_host))


@pytest.fixture
def clock():
    return types.SimpleNamespace(day=DAY)


@pytest.fixture
def limits(clock):
    return DailyLimits(MemoryStore(), per_visitor=3, everyone=5, today=lambda: clock.day)


def use(limits, address, chapters):
    visitor = limits.visitor_key(address)
    for _ in range(chapters):
        assert limits.blocked(visitor) is None
        limits.record(visitor)
    return visitor


# === Counting ===

def test_each_visitor_gets_three_chapters_a_day(limits):
    alice = use(limits, "203.0.113.7", 3)
    assert limits.blocked(alice) == VISITOR
    assert limits.blocked(limits.visitor_key("198.51.100.9")) is None


def test_the_global_cap_stops_everyone(limits):
    use(limits, "203.0.113.7", 3)
    use(limits, "198.51.100.9", 2)
    assert limits.blocked(limits.visitor_key("192.0.2.44")) == EVERYONE


def test_limits_reset_the_next_day(limits, clock):
    alice = use(limits, "203.0.113.7", 3)
    clock.day += timedelta(days=1)
    assert limits.blocked(limits.visitor_key("203.0.113.7")) is None
    assert limits.visitor_key("203.0.113.7") != alice


def test_zero_turns_a_limit_off(clock):
    limits = DailyLimits(MemoryStore(), per_visitor=0, everyone=0, today=lambda: clock.day)
    use(limits, "203.0.113.7", 50)


def test_counts_survive_a_restart_through_the_store(clock):
    # A cold start makes a new DailyLimits; the store (a modal.Dict on Modal) carries the counts and salt.
    store = MemoryStore()
    use(DailyLimits(store, 3, 0, today=lambda: clock.day), "203.0.113.7", 3)
    after_restart = DailyLimits(store, 3, 0, today=lambda: clock.day)
    assert after_restart.blocked(after_restart.visitor_key("203.0.113.7")) == VISITOR


# === Privacy ===

def test_the_raw_address_is_never_stored(limits):
    use(limits, "203.0.113.7", 2)
    assert "203.0.113.7" not in json.dumps(limits.store.data)


def test_the_same_visitor_hashes_differently_each_day(limits, clock):
    today = limits.visitor_key("203.0.113.7")
    assert limits.visitor_key("203.0.113.7") == today
    clock.day += timedelta(days=1)
    assert limits.visitor_key("203.0.113.7") != today


def test_old_salts_are_deleted(limits, clock):
    limits.visitor_key("203.0.113.7")
    clock.day += timedelta(days=1)
    limits.visitor_key("203.0.113.7")
    assert [k for k in limits.store.data if k.startswith("salt:")] == [f"salt:{clock.day}"]


def test_the_proxy_warning_never_contains_the_address(limits, caplog):
    with caplog.at_level(logging.WARNING, logger="app.limits"):
        limits.visitor_key("10.1.2.3")
    assert "TRUSTED_PROXY_HOPS" in caplog.text and "10.1.2.3" not in caplog.text


# === Which address identifies a visitor ===

def test_by_default_a_forged_forwarded_header_is_ignored():
    assert client_address(request("203.0.113.7", forwarded="1.1.1.1")) == "203.0.113.7"


def test_behind_one_proxy_the_entry_it_appended_is_used():
    # The client sent "1.1.1.1"; the proxy appended the address it really saw.
    assert client_address(request("10.0.0.5", forwarded="1.1.1.1, 203.0.113.7"), trusted_proxy_hops=1) == "203.0.113.7"


def test_spoofing_the_first_entry_does_not_escape_the_limit(limits):
    visitors = {limits.visitor_key(client_address(request("10.0.0.5", forwarded=f"{fake}, 203.0.113.7"), 1))
                for fake in ("1.1.1.1", "2.2.2.2", "3.3.3.3")}
    assert len(visitors) == 1


def test_visitors_behind_the_same_proxy_get_their_own_limits(limits):
    # Without trusting the proxy, everyone would arrive as 10.0.0.5 and share one bucket.
    alice = limits.visitor_key(client_address(request("10.0.0.5", forwarded="203.0.113.7"), 1))
    bob = limits.visitor_key(client_address(request("10.0.0.5", forwarded="198.51.100.9"), 1))
    assert alice != bob


def test_a_short_forwarded_header_falls_back_to_the_connection():
    assert client_address(request("203.0.113.7"), trusted_proxy_hops=1) == "203.0.113.7"


class FailsOnWrite(MemoryStore):
    def put(self, key, value):
        raise ConnectionError("store unreachable")


def test_a_failed_count_is_kept_by_the_fallback(clock):
    shared = DailyLimits(FailsOnWrite(), 3, 60, today=lambda: clock.day)
    guarded = GuardedLimits(shared, DailyLimits(MemoryStore(), 0, 1, today=lambda: clock.day))
    counter, visitor, reached = guarded.check("203.0.113.7")
    assert counter is guarded.fallback and reached is None  # making the salt needs a write, so it fell back
    guarded.record(counter, visitor)
    assert guarded.check("198.51.100.9")[2] == EVERYONE


def test_the_fallback_cap_is_never_zero(monkeypatch):
    import importlib

    from app import config

    monkeypatch.setenv("FALLBACK_CHAPTERS_PER_DAY", "0")
    try:
        assert importlib.reload(config).FALLBACK_CHAPTERS_PER_DAY == 1
    finally:
        monkeypatch.delenv("FALLBACK_CHAPTERS_PER_DAY")
        importlib.reload(config)


class FailsOnCount(MemoryStore):
    def put(self, key, value):
        if key.startswith("count:"):
            raise ConnectionError("store unreachable")
        super().put(key, value)


def test_a_count_that_fails_after_a_good_check_still_counts_towards_the_fallback(clock):
    guarded = GuardedLimits(DailyLimits(FailsOnCount(), 3, 60, today=lambda: clock.day),
                            DailyLimits(MemoryStore(), 0, 1, today=lambda: clock.day))
    counter, visitor, _ = guarded.check("203.0.113.7")
    assert counter is guarded.shared
    guarded.record(counter, visitor)
    assert guarded.fallback.store.get(f"count:{clock.day}:all") == 1
