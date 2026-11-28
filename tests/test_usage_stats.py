"""The daily usage report built from the event log."""
import json

from scripts.usage_stats import daily_rows, format_table, read_events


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
