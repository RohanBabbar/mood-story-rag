"""Usage events: only short labels and numbers, one file per container, and writing never breaks a chapter."""
import json
import logging
import types

import pytest

from app import events, main
from app.events import ANALYSIS, CHAPTER_FAILED, CHAPTER_OK, LIMIT_HIT, LIMITER_FALLBACK, EventLog
from app.llm import StoryError


def lines(log):
    return [json.loads(line) for line in log.path.read_text().splitlines()]


def test_an_event_has_only_the_allowed_fields(tmp_path):
    log = EventLog(tmp_path)
    log.write(CHAPTER_OK, "a" * 32, model="gpt-oss-120b", prompt_tokens=900, completion_tokens=410, total_tokens=1310)
    (record,) = lines(log)
    assert set(record) == {"ts", "visitor", "event", "model", "prompt_tokens", "completion_tokens", "total_tokens"}
    assert record["ts"].endswith("+00:00")  # UTC


def test_each_container_writes_its_own_file(tmp_path):
    assert EventLog(tmp_path).path != EventLog(tmp_path).path


@pytest.mark.parametrize("bad", [
    {"prompt": "A door in the sea"},          # not an allowed field
    {"model": "x" * 500},                     # free text where a label belongs
    {"total_tokens": "1310"},                 # wrong type
])
def test_anything_else_is_refused_without_raising(tmp_path, caplog, bad):
    log = EventLog(tmp_path)
    with caplog.at_level(logging.WARNING, logger="app.events"):
        log.write(CHAPTER_OK, **bad)
    assert not log.path.exists()
    assert "Could not write a usage event" in caplog.text
    assert "door" not in caplog.text and "xxxx" not in caplog.text


def test_every_append_is_committed(tmp_path):
    commits = []
    log = EventLog(tmp_path, commit=lambda: commits.append(len(log.path.read_text().splitlines())))
    log.write(CHAPTER_OK)
    log.write(LIMIT_HIT, limit="visitor")
    assert commits == [1, 2]  # committed after each line, with that line already on disk


def test_a_failing_volume_never_breaks_a_chapter(tmp_path, fake_models, monkeypatch, caplog):
    def broken_commit():
        raise OSError("volume busy")

    monkeypatch.setattr(main, "events", EventLog(tmp_path, commit=broken_commit))
    with caplog.at_level(logging.WARNING, logger="app.events"):
        story = write_once()
    assert len(story["chapters"]) == 1
    assert "Could not write a usage event (OSError)" in caplog.text


def test_logging_off_writes_nothing(tmp_path):
    log = EventLog(None)
    log.write(CHAPTER_OK)
    assert log.path is None and list(tmp_path.iterdir()) == []


# === Events from the app ===

SECRET_PROMPT = "Premise mentioning the codeword AZURE-HERON"
SECRET_LORE = "Lore mentioning the codeword VELVET-ANCHOR"
FAKE_KEY = "gsk_this_is_a_fake_key_0123456789"
ADDRESS = "203.0.113.77"


@pytest.fixture
def log(tmp_path, monkeypatch):
    log = EventLog(tmp_path)
    monkeypatch.setattr(main, "events", log)
    monkeypatch.setattr(main, "limits", main.GuardedLimits(main.DailyLimits(main.MemoryStore(), 1, 0),
                                                           main.DailyLimits(main.MemoryStore(), 1, 10)))
    return log


def write_once(prompt="A door in the sea", lore=None):
    req = types.SimpleNamespace(headers={}, client=types.SimpleNamespace(host=ADDRESS))
    updates = list(main.write_chapter(prompt, "Fantasy", "Eerie", "Watercolor", main.new_story(), lore, True,
                                      "Short", main.FINE_TUNED, request=req))
    return updates[-1][0]


def test_the_log_never_holds_prompts_stories_lore_keys_or_addresses(log, fake_models, monkeypatch):
    from app import llm

    monkeypatch.setattr(llm, "GROQ_API_KEY", FAKE_KEY)
    # Retrieval is stubbed: a real FAISS index here can clash with PyTorch's OpenMP in later tests on macOS.
    monkeypatch.setattr(main, "retrieve_context", lambda query, lore: SECRET_LORE)
    story = write_once(SECRET_PROMPT, lore=object())
    assert SECRET_LORE in fake_models["messages"][0]["content"]  # the lore really reached the model
    write_once(SECRET_PROMPT)  # over the limit: a limit_hit event
    text = log.path.read_text()
    for private in (SECRET_PROMPT, "AZURE-HERON", "VELVET-ANCHOR", FAKE_KEY, ADDRESS,
                    story["chapters"][0]["text"][:40], "Mira"):
        assert private not in text
    ok, analysis, hit = lines(log)
    assert ok["event"] == CHAPTER_OK and ok["model"] == "gpt-oss-120b" and ok["total_tokens"] == 1310
    # The analysis model has its own rate limit, so its tokens are logged separately.
    assert analysis["event"] == ANALYSIS and analysis["model"] == "gpt-oss-20b" and analysis["total_tokens"] == 1000
    assert analysis["visitor"] == ok["visitor"]
    assert hit == {"ts": hit["ts"], "event": LIMIT_HIT, "visitor": ok["visitor"], "limit": "visitor", "byo": False}
    assert ok["byo"] is False


def test_a_failed_chapter_is_logged_as_failed(log, fake_models, monkeypatch):
    def failing_stream(messages, length, token, use_adapter=True, usage=None, api_key=None):
        usage["model"] = "gpt-oss-120b"
        raise StoryError("Model request timed out")
        yield

    monkeypatch.setattr(main, "stream_story", failing_stream)
    write_once()
    (failed,) = lines(log)
    assert failed["event"] == CHAPTER_FAILED and failed["model"] == "gpt-oss-120b" and len(failed["visitor"]) == 32


def test_the_limiter_fallback_is_logged_once(log, fake_models, monkeypatch):
    class Broken(main.MemoryStore):
        def get(self, key, default=None):
            raise ConnectionError("store unreachable")

    monkeypatch.setattr(main, "limits", main.GuardedLimits(
        main.DailyLimits(Broken(), 3, 60), main.DailyLimits(main.MemoryStore(), 0, 10),
        on_fallback=lambda: main.events.write(LIMITER_FALLBACK)))
    write_once()
    write_once()
    assert [e["event"] for e in lines(log)] == [LIMITER_FALLBACK, CHAPTER_OK, ANALYSIS, CHAPTER_OK, ANALYSIS]


def test_only_known_event_types_exist():
    assert events.EVENT_TYPES == {"chapter_ok", "chapter_failed", "limit_hit", "limiter_fallback", "analysis", "visit"}


def test_the_model_source_is_a_short_label_in_the_log():
    record = events.clean_record(CHAPTER_OK, "v" * 32, model="openai/gpt-oss-120b", model_source="response")
    assert record["model_source"] == "response"


def test_a_chapter_past_the_deadline_stops_cleanly_is_logged_failed_and_not_counted(log, fake_models, monkeypatch):
    import time

    closed, warnings = [], []

    def endless(messages, length, token, use_adapter=True, usage=None, api_key=None):
        usage["model"] = "openai/gpt-oss-120b"
        try:
            while True:  # a reply that keeps coming, so only the total deadline can stop it
                time.sleep(0.05)
                yield "and then "
        finally:
            closed.append(True)

    working = main.stream_story
    monkeypatch.setattr(main, "CHAPTER_DEADLINE_SECONDS", 0.3)
    monkeypatch.setattr(main, "stream_story", endless)
    monkeypatch.setattr(main.gr, "Warning", warnings.append)
    started = time.monotonic()
    story = write_once()
    assert time.monotonic() - started < 2
    assert story["chapters"] == []  # the half-written chapter is dropped; the story is as it was
    assert closed == [True]  # the model request was ended, not left running
    assert warnings == [main.TOO_SLOW] and "wasn't counted" in main.TOO_SLOW
    (failed,) = lines(log)
    assert failed["event"] == CHAPTER_FAILED and failed["model"] == "openai/gpt-oss-120b"
    # The limit is 1 chapter a day; the stopped one didn't use it, so this one is allowed and counted.
    monkeypatch.setattr(main, "stream_story", working)
    assert len(write_once()["chapters"]) == 1
    assert [e["event"] for e in lines(log)] == [CHAPTER_FAILED, CHAPTER_OK, ANALYSIS]


def test_the_deadline_is_5_minutes_by_default():
    from app import config

    assert config.CHAPTER_DEADLINE_SECONDS == 300 and "5 minutes" in main.TOO_SLOW


# === ?ref= tags ===

KNOWN = ("gallery", "resume", "linkedin", "github")


@pytest.mark.parametrize("value, label", [
    ("gallery", "gallery"), ("  GitHub ", "github"), ("resume", "resume"),
    ("newsletter", "other"),                # well-formed but not a known tag
    ("jane.doe@example.com", "other"),      # never free text in the log
    ("<script>", "other"), ("a" * 33, "other"), ("gallery-" + "x" * 30, "other"),
    ("", None), ("   ", None), (None, None),
])
def test_a_ref_becomes_a_known_tag_or_other(value, label):
    assert events.ref_label(value, KNOWN) == label


def test_default_known_refs_are_valid_labels():
    from app import config

    assert set(KNOWN) <= set(config.KNOWN_REFS)
    assert all(events.REF_PATTERN.fullmatch(r) for r in config.KNOWN_REFS)


def request_from(ref):
    params = {"ref": ref} if ref is not None else {}
    return types.SimpleNamespace(headers={}, client=types.SimpleNamespace(host=ADDRESS), query_params=params)


def write_from(ref):
    updates = list(main.write_chapter("A door in the sea", "Fantasy", "Eerie", "Watercolor", main.new_story(), None,
                                      True, "Short", main.FINE_TUNED, request=request_from(ref)))
    return updates[-1][0]


def test_chapter_events_carry_the_pages_ref(log, fake_models, monkeypatch):
    monkeypatch.setattr(main, "KNOWN_REFS", KNOWN)
    write_from("gallery")
    write_from("gallery")  # over the 1-chapter limit
    ok, analysis, hit = lines(log)
    assert ok["ref"] == analysis["ref"] == hit["ref"] == "gallery"


def test_an_unknown_ref_is_logged_as_other_and_no_ref_as_nothing(log, fake_models, monkeypatch):
    monkeypatch.setattr(main, "limits", main.GuardedLimits(main.DailyLimits(main.MemoryStore(), 0, 0),
                                                           main.DailyLimits(main.MemoryStore(), 0, 10)))
    write_from("jane.doe@example.com")
    write_from(None)
    first_ok, _, second_ok, _ = lines(log)
    assert first_ok["ref"] == "other" and "jane" not in log.path.read_text()
    assert "ref" not in second_ok


def test_a_failed_chapter_carries_the_ref_too(log, fake_models, monkeypatch):
    def failing_stream(messages, length, token, use_adapter=True, usage=None, api_key=None):
        raise StoryError("Model request timed out")
        yield

    monkeypatch.setattr(main, "stream_story", failing_stream)
    write_from("linkedin")
    (failed,) = lines(log)
    assert failed["event"] == CHAPTER_FAILED and failed["ref"] == "linkedin"


def test_opening_the_page_logs_a_visit_with_its_ref(log):
    main.log_visit(request_from("resume"))
    main.log_visit(request_from(None))
    tagged, plain = lines(log)
    assert tagged["event"] == "visit" and tagged["ref"] == "resume" and len(tagged["visitor"]) == 32
    assert "ref" not in plain and ADDRESS not in log.path.read_text()


def test_a_visit_that_cannot_be_logged_never_breaks_the_page(log, monkeypatch, caplog):
    class Broken:
        def visitor(self, address):
            raise RuntimeError(ADDRESS)

    monkeypatch.setattr(main, "limits", Broken())
    with caplog.at_level(logging.WARNING):
        main.log_visit(request_from("gallery"))  # no exception
    assert "Could not log a visit (RuntimeError)" in caplog.text and ADDRESS not in caplog.text


def test_the_app_logs_a_visit_when_the_page_loads():
    demo = main.create_app()
    loads = [d for d in demo.config["dependencies"] if any(t[1] == "load" for t in d["targets"])]
    assert any(demo.fns[d["id"]].fn is main.log_visit for d in loads)
