"""Anonymous usage events: one JSON line per generation, kept on a modal.Volume.

Only the fields in FIELDS can be written, and each must be a short string or a number, so prompts,
stories, lore, keys and addresses can't end up in the log even by mistake. Writing never raises:
a broken log must not break a chapter.
"""
import json
import logging
import re
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path

logger = logging.getLogger(__name__)

CHAPTER_OK, CHAPTER_FAILED, LIMIT_HIT, LIMITER_FALLBACK = "chapter_ok", "chapter_failed", "limit_hit", "limiter_fallback"
ANALYSIS = "analysis"  # the JSON analysis after a chapter, on its own model with its own rate limit
VISIT = "visit"  # the app page was opened (with its ?ref= tag, if any)
EVENT_TYPES = {CHAPTER_OK, CHAPTER_FAILED, LIMIT_HIT, LIMITER_FALLBACK, ANALYSIS, VISIT}
# Every field a line may have, with its type. Strings are short labels, never free text.
# "model_source" is "response" (the ID the provider returned) or "requested" (the ID we asked for).
FIELDS = {"ts": str, "visitor": str, "event": str, "limit": str, "model": str, "model_source": str,
          "ref": str,  # where the visitor came from: a known ?ref= tag or "other" (see ref_label)
          "prompt_tokens": int, "completion_tokens": int, "total_tokens": int,
          "byo": bool}  # the visitor used their own Groq key (never the key itself)
MAX_LABEL = 80  # longer than any model id or hash; anything longer is not a label


REF_PATTERN = re.compile(r"[a-z0-9-]{1,32}")


def ref_label(value, known):
    """A ?ref= value as a short label: one of the `known` tags, "other" for anything else, or None
    when there is none. Only letters, digits and hyphens, at most 32 characters, ever reach the log."""
    if value is None or not str(value).strip():
        return None
    label = str(value).strip().lower()
    return label if REF_PATTERN.fullmatch(label) and label in known else "other"


def volume_committer(name):
    """Commit the Volume after each write, so an event survives even an unexpected container kill.

    Modal commits mounted Volumes in the background every few seconds and once more on a clean
    shutdown, so without this, a killed container could lose its last few seconds of events.
    """
    import modal

    volume = modal.Volume.from_name(name)
    return volume.commit


def clean_record(event, visitor=None, **fields):
    if event not in EVENT_TYPES:
        raise ValueError(f"unknown event type {event!r}")
    record = {"ts": datetime.now(UTC).isoformat(timespec="seconds"), "event": event, "visitor": visitor, **fields}
    clean = {}
    for key, value in record.items():
        if value is None:
            continue
        kind = FIELDS.get(key)
        if kind is None:
            raise ValueError(f"field {key!r} is not allowed in usage events")
        if not isinstance(value, kind) or (isinstance(value, bool) and kind is not bool) or \
                (kind is str and len(value) > MAX_LABEL):
            raise ValueError(f"field {key!r} must be a short {kind.__name__}")
        clean[key] = value
    return clean


class EventLog:
    """Append-only JSONL. One file per container, so two containers never write the same file
    (Modal Volumes resolve concurrent writes to one file as "last write wins")."""

    def __init__(self, directory=None, commit=None):
        self.path = None
        if directory:
            stamp = datetime.now(UTC).strftime("%Y-%m-%d")
            self.path = Path(directory) / f"events-{stamp}-{uuid.uuid4().hex[:8]}.jsonl"
        self.commit = commit
        self.lock = threading.Lock()

    def write(self, event, visitor=None, **fields):
        if self.path is None:
            return  # logging is off (local runs)
        try:
            line = json.dumps(clean_record(event, visitor, **fields), separators=(",", ":"))
            with self.lock:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a") as f:
                    f.write(line + "\n")
                if self.commit:
                    self.commit()
        except Exception as e:
            # The error's type only: its message could quote the values that were refused.
            logger.warning("Could not write a usage event (%s)", type(e).__name__)
