"""Daily usage from the anonymous event log.

Download the log from Modal first (the Volume is created on the first deploy):
    modal volume get mood-story-events / usage-log
Then, from the project root:
    python -m scripts.usage_stats usage-log
"""
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

COLUMNS = ("day", "ok", "failed", "visitors", "limit:visitor", "limit:everyone", "fallbacks",
           "tokens mean", "median", "p95")


def read_events(paths):
    """Every event in the given files or folders. Unreadable lines are skipped and counted."""
    files = []
    for path in map(Path, paths):
        files += sorted(path.rglob("*.jsonl")) if path.is_dir() else [path]
    events, skipped = [], 0
    for file in files:
        for line in file.read_text().splitlines():
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                skipped += 1
    return events, skipped


def p95(values):
    if len(values) < 2:
        return values[0] if values else None
    return statistics.quantiles(values, n=20, method="inclusive")[18]


def daily_rows(events):
    days = defaultdict(list)
    for event in events:
        days[event.get("ts", "")[:10]].append(event)
    rows = []
    for day in sorted(days):
        counts = Counter(e.get("event") for e in days[day])
        limits = Counter(e.get("limit") for e in days[day] if e.get("event") == "limit_hit")
        tokens = [e["total_tokens"] for e in days[day] if e.get("event") == "chapter_ok" and "total_tokens" in e]
        rows.append({
            "day": day, "ok": counts["chapter_ok"], "failed": counts["chapter_failed"],
            # Hashes use a new salt each day, so visitors can only be counted within a day.
            "visitors": len({e["visitor"] for e in days[day] if e.get("visitor")}),
            "limit:visitor": limits["visitor"], "limit:everyone": limits["everyone"],
            "fallbacks": counts["limiter_fallback"],
            "tokens mean": round(statistics.mean(tokens)) if tokens else None,
            "median": round(statistics.median(tokens)) if tokens else None,
            "p95": round(p95(tokens)) if tokens else None,
        })
    return rows


def format_table(rows):
    cells = [list(COLUMNS)] + [["-" if r[c] is None else str(r[c]) for c in COLUMNS] for r in rows]
    widths = [max(len(row[i]) for row in cells) for i in range(len(COLUMNS))]
    return "\n".join("  ".join(cell.rjust(width) for cell, width in zip(row, widths, strict=True)) for row in cells)


def main(paths):
    if not paths:
        sys.exit(__doc__)
    events, skipped = read_events(paths)
    print(format_table(daily_rows(events)))
    if skipped:
        print(f"\n{skipped} unreadable line(s) skipped")


if __name__ == "__main__":
    main(sys.argv[1:])
