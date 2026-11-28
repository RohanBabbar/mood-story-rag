"""Bring-your-own Groq key: used per request only, never shared, stored or logged, with its own limit."""
import json
import logging
import threading
import types
from typing import ClassVar
from unittest import mock

import pytest
from huggingface_hub.errors import HfHubHTTPError

from app import llm, main
from app.events import EventLog

KEY_A = "gsk_visitor_a_0123456789abcdefghij"
KEY_B = "gsk_visitor_b_9876543210zyxwvutsrq"
SERVER_KEY = "gsk_server_key_not_real"


class Chunk(dict):
    __getattr__ = dict.get


def text_chunk(text):
    return Chunk(choices=[types.SimpleNamespace(delta=types.SimpleNamespace(content=text))])


class RecordingClient:
    """Stands in for InferenceClient: records which key each client was built with, per thread."""

    built: ClassVar[list] = []  # (thread name, api_key, model)
    overlap = None  # a Barrier that makes two sessions' story calls run at the same time
    reject = None  # if set, every call fails with this HTTP status

    def __init__(self, base_url=None, api_key=None, timeout=None, provider=None):
        self.api_key = api_key

    def chat_completion(self, messages, model, **kwargs):
        RecordingClient.built.append((threading.current_thread().name, self.api_key, model))
        if RecordingClient.reject:
            response = mock.Mock(status_code=RecordingClient.reject, headers={}, url="https://api.groq.com")
            # The worst case: the provider's error message quotes the key it was given.
            raise HfHubHTTPError(f"Invalid API Key: {self.api_key}", response=response)
        if model == llm.TEXT_MODEL and RecordingClient.overlap:
            RecordingClient.overlap.wait(timeout=5)
        reply = json.dumps({"summary": "s", "choices": ["a"]}) if model == llm.ANALYSIS_MODEL else "Mira opened the door."
        return iter([text_chunk(reply), Chunk(choices=[], usage={"prompt_tokens": 5, "completion_tokens": 5,
                                                                 "total_tokens": 10})])


@pytest.fixture
def groq(monkeypatch, tmp_path, output_dir):
    monkeypatch.setattr(llm, "TEXT_PROVIDER", "groq")
    monkeypatch.setattr(main, "TEXT_PROVIDER", "groq")
    monkeypatch.setattr(llm, "GROQ_API_KEY", SERVER_KEY)
    monkeypatch.setattr(llm, "TEXT_FALLBACK_MODELS", [])
    RecordingClient.built, RecordingClient.overlap, RecordingClient.reject = [], None, None
    log = EventLog(tmp_path / "events")
    monkeypatch.setattr(main, "events", log)
    for name, per_visitor, everyone in (("limits", 3, 1), ("byo_limits", 10, 0)):
        monkeypatch.setattr(main, name, main.GuardedLimits(
            main.DailyLimits(main.MemoryStore(), per_visitor, everyone),
            main.DailyLimits(main.MemoryStore(), per_visitor, 10)))
    with mock.patch("huggingface_hub.InferenceClient", RecordingClient):
        yield log


def write(own_key="", address="203.0.113.7"):
    req = types.SimpleNamespace(headers={}, client=types.SimpleNamespace(host=address))
    *_, last = main.write_chapter("A door in the sea", "Fantasy", "Eerie", main.NO_ILLUSTRATIONS, main.new_story(),
                                  None, True, "Short", main.FINE_TUNED, own_key, request=req)
    return last[0]


def test_the_visitors_key_is_used_for_both_the_story_and_the_analysis(groq):
    assert len(write(KEY_A)["chapters"]) == 1
    assert {(key, model) for _, key, model in RecordingClient.built} == {
        (KEY_A, llm.TEXT_MODEL), (KEY_A, llm.ANALYSIS_MODEL)}


def test_without_a_key_the_server_key_is_used(groq):
    write()
    assert {key for _, key, _ in RecordingClient.built} == {SERVER_KEY}


def test_two_sessions_at_once_never_see_each_others_key(groq):
    RecordingClient.overlap = threading.Barrier(2)  # both story calls are in flight together
    sessions = [threading.Thread(target=write, args=(key, addr), name=key)
                for key, addr in ((KEY_A, "203.0.113.7"), (KEY_B, "198.51.100.9"))]
    for t in sessions:
        t.start()
    for t in sessions:
        t.join(timeout=10)
    assert not RecordingClient.overlap.broken  # they really did overlap
    assert len(RecordingClient.built) == 4
    assert all(thread == key for thread, key, _ in RecordingClient.built)


def test_a_rejected_key_appears_nowhere(groq, caplog, recwarn):
    RecordingClient.reject = 401
    with caplog.at_level(logging.DEBUG):
        story = write(KEY_A)
    assert story["chapters"] == []
    shown = " ".join(str(w.message) for w in recwarn)
    assert "rejected your API key" in shown
    events_text = "".join(p.read_text() for p in groq.path.parent.glob("*.jsonl"))
    for place in (shown, caplog.text, events_text, json.dumps(story)):
        assert KEY_A not in place


def test_the_error_does_not_carry_the_providers_message(groq):
    RecordingClient.reject = 401
    with pytest.raises(llm.StoryError) as caught:
        "".join(llm.stream_story([], api_key=KEY_A))
    error = caught.value
    assert KEY_A not in str(error)
    assert error.__cause__ is None and error.__suppress_context__  # the raw provider error is dropped


def test_any_other_failure_with_a_visitor_key_is_reworded(groq, monkeypatch):
    def broken(*args, **kwargs):
        raise ConnectionError(f"could not connect using {KEY_A}")
        yield

    monkeypatch.setattr(llm, "_call_api", broken)
    with pytest.raises(llm.StoryError) as caught:
        "".join(llm.stream_story([], api_key=KEY_A))
    assert KEY_A not in str(caught.value) and caught.value.__cause__ is None


def test_own_key_visitors_skip_the_global_cap_but_have_their_own_limit(groq, recwarn):
    write(address="198.51.100.9")  # uses up the global cap of 1 for server-key chapters
    assert write(address="203.0.113.7")["chapters"] == []  # the next free visitor is stopped
    for _ in range(10):
        assert len(write(KEY_A, address="203.0.113.7")["chapters"]) == 1
    assert write(KEY_A, address="203.0.113.7")["chapters"] == []
    assert "today's 10 chapters" in str(recwarn[-1].message)


def test_events_say_whether_a_key_was_brought_never_which(groq):
    write(KEY_A)
    write()
    lines = [json.loads(line) for p in groq.path.parent.glob("*.jsonl") for line in p.read_text().splitlines()]
    assert [(e["event"], e["byo"]) for e in lines] == [
        ("chapter_ok", True), ("analysis", True), ("chapter_ok", False), ("analysis", False)]
    assert KEY_A not in json.dumps(lines)


@pytest.mark.parametrize("bad", ["sk-openai-style", "gsk_has space", "gsk_" + "x" * 300])
def test_malformed_keys_are_refused_without_echoing_them(groq, recwarn, bad):
    assert write(bad)["chapters"] == []
    message = str(recwarn[-1].message)
    assert "doesn't look like a Groq API key" in message and bad not in message
    assert RecordingClient.built == []


def test_the_key_field_is_a_password_input_and_telemetry_is_off(monkeypatch):
    monkeypatch.setattr(main, "TEXT_PROVIDER", "groq")
    demo = main.create_app()
    (field,) = [b for b in demo.blocks.values() if getattr(b, "type", None) == "password"]
    assert field.max_length == 200
    assert demo.analytics_enabled is False
    import os

    assert os.environ["GRADIO_ANALYTICS_ENABLED"] == "False"
