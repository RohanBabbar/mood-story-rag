"""The daily usage report built from the event log."""
import json

from scripts import usage_stats
from scripts.usage_stats import MODEL_COLUMNS, daily_rows, format_table, model_name, model_rows, read_events


def event(day, kind, visitor="v1", **fields):
    return {"ts": f"{day}T10:00:00+00:00", "event": kind, "visitor": visitor, **fields}


def test_daily_counts_visitors_limits_and_token_spread(tmp_path):
    rows = [event("2026-11-27", "chapter_ok", "a", total_tokens=t) for t in (1000, 2000, 3000)]
    rows += [event("2026-11-27", "chapter_ok", "b", total_tokens=4000),
             event("2026-11-27", "chapter_failed", "b"),
             event("2026-11-27", "limit_hit", "a", limit="visitor"),
             event("2026-11-27", "limit_hit", "c", limit="everyone"),
             event("2026-11-27", "limiter_fallback", None),
             event("2026-11-28", "chapter_ok", "a")]  # no token counts reported
    (tmp_path / "events-a.jsonl").write_text("\n".join(map(json.dumps, rows[:4])) + "\n")
    (tmp_path / "events-b.jsonl").write_text("\n".join(map(json.dumps, rows[4:])) + "\nnot json\n")

    events, skipped = read_events([tmp_path])
    first, second = daily_rows(events)
    assert skipped == 1
    assert first == {"day": "2026-11-27", "ok": 4, "failed": 1, "visitors": 3, "limit:visitor": 1,
                     "limit:everyone": 1, "fallbacks": 1, "tokens mean": 2500, "median": 2500, "p95": 3850}
    assert second["ok"] == 1 and second["tokens mean"] is None
    table = format_table([first, second])
    assert "2026-11-28" in table and table.splitlines()[0].split()[0] == "day"


def test_tokens_are_totalled_per_model_so_each_limit_can_be_checked():
    events = [event("2026-11-27", "chapter_ok", model="gpt-oss-120b", total_tokens=1300),
              event("2026-11-27", "chapter_ok", model="gpt-oss-120b", total_tokens=1700),
              event("2026-11-27", "analysis", model="gpt-oss-20b", total_tokens=900),
              event("2026-11-27", "chapter_ok", model="gpt-oss-120b")]  # no counts: not totalled
    assert model_rows(events) == [
        {"day": "2026-11-27", "model": "gpt-oss-120b", "calls": 2, "total tokens": 3000},
        {"day": "2026-11-27", "model": "gpt-oss-20b", "calls": 1, "total tokens": 900},
    ]
    assert "gpt-oss-20b" in format_table(model_rows(events), MODEL_COLUMNS)


def test_a_model_counts_once_with_or_without_its_vendor_prefix(tmp_path):
    lines = [
        {"ts": "2026-12-01T10:00:00+00:00", "event": "chapter_ok", "model": "gpt-oss-120b", "total_tokens": 1000},
        {"ts": "2026-12-01T11:00:00+00:00", "event": "chapter_ok", "model": "openai/gpt-oss-120b",
         "model_source": "response", "total_tokens": 2000},
        {"ts": "2026-12-01T11:00:01+00:00", "event": "analysis", "model": "qwen/qwen3.8-27b", "total_tokens": 500},
    ]
    log = tmp_path / "events.jsonl"
    raw = "".join(json.dumps(line) + "\n" for line in lines)
    log.write_text(raw)
    events, _ = read_events([log])
    assert model_rows(events) == [
        {"day": "2026-12-01", "model": "gpt-oss-120b", "calls": 2, "total tokens": 3000},
        {"day": "2026-12-01", "model": "qwen3.8-27b", "calls": 1, "total tokens": 500},
    ]
    assert log.read_text() == raw  # the raw log is only read, never rewritten
    assert model_name(None) == "?"


def test_visits_and_chapters_are_counted_per_ref_tag():
    day = "2026-12-01T10:00:00+00:00"
    events = [
        {"ts": day, "event": "visit", "visitor": "a", "ref": "gallery"},
        {"ts": day, "event": "visit", "visitor": "a", "ref": "gallery"},  # same visitor, page reloaded
        {"ts": day, "event": "visit", "visitor": "b", "ref": "gallery"},
        {"ts": day, "event": "chapter_ok", "visitor": "a", "ref": "gallery", "total_tokens": 9},
        {"ts": day, "event": "visit", "visitor": "c", "ref": "other"},
        {"ts": day, "event": "visit", "visitor": "d"},
        {"ts": day, "event": "analysis", "visitor": "a", "ref": "gallery"},  # not a chapter
    ]
    assert usage_stats.ref_rows(events) == [
        {"day": "2026-12-01", "ref": "-", "visits": 1, "visitors": 1, "chapters": 0},
        {"day": "2026-12-01", "ref": "gallery", "visits": 3, "visitors": 2, "chapters": 1},
        {"day": "2026-12-01", "ref": "other", "visits": 1, "visitors": 1, "chapters": 0},
    ]
    table = format_table(usage_stats.ref_rows(events), usage_stats.REF_COLUMNS)
    assert table.splitlines()[0].split() == ["day", "ref", "visits", "visitors", "chapters"]
