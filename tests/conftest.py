"""Shared test setup.

Tests never call real models or the network: model calls are replaced with small fakes, so the
suite runs in seconds, costs nothing, and checks our own logic rather than a model's mood.
"""
import os
import re
import zlib

import numpy as np
import pytest

# Must be set before `app` is imported: config reads the environment once at import time.
# Real environment variables take precedence over .env, so the developer's real token is never used.
os.environ.update({
    "MODEL_BACKEND": "api",
    "HF_TOKEN": "hf_test_token_not_real",
    "GROQ_API_KEY": "",  # empty, so the defaults are the HF provider; Groq tests switch it on
    "REQUIRE_LOGIN": "false",
    "CHAPTERS_PER_DAY": "0",
    "GLOBAL_CHAPTERS_PER_DAY": "0",
    "LIMITS_DICT": "",
    "TRUSTED_PROXY_HOPS": "0",
})


def fake_embed(texts):
    """Deterministic bag-of-words vectors: texts sharing words point the same way.

    Stands in for the MiniLM embedder so retrieval tests need no model download.
    """
    vectors = np.zeros((len(texts), 256), dtype="float32")
    for row, text in enumerate(texts):
        for word in re.findall(r"[a-z]+", text.lower()):
            vectors[row, zlib.crc32(word.encode()) % 256] += 1
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.where(norms == 0, 1, norms)


@pytest.fixture(autouse=True)
def offline_embeddings(monkeypatch):
    import app.rag_pipeline

    monkeypatch.setattr(app.rag_pipeline, "_embed", fake_embed)


@pytest.fixture
def output_dir(tmp_path, monkeypatch):
    """Send generated files (images, zips) to a temporary folder."""
    import app.main
    import app.multimodal

    monkeypatch.setattr(app.main, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(app.multimodal, "OUTPUT_DIR", tmp_path)
    return tmp_path


@pytest.fixture
def fake_models(monkeypatch, output_dir):
    """Replace the story, analysis and image models in app.main with instant fakes."""
    import app.main

    calls = {}

    def stream_story(messages, length, token, use_adapter=True, usage=None, api_key=None):
        calls["messages"], calls["use_adapter"] = messages, use_adapter
        if usage is not None:
            usage.update(model="gpt-oss-120b", prompt_tokens=900, completion_tokens=410, total_tokens=1310)
        yield "Mira opened the door. " + "The tide whispered her name. " * 10
        yield "The sea poured in, and"   # cut off mid-sentence, like a real token limit

    def analyze_chapter(text, summary, cast, token, usage=None, api_key=None):
        if usage is not None:
            usage.update(model="gpt-oss-20b", prompt_tokens=700, completion_tokens=300, total_tokens=1000)
        return {"summary": "Mira opens a door.", "cast": {**cast, "Mira": "young girl, red hair"},
                "scene": "Mira at the door", "scene_characters": ["Mira"], "choices": ["A", "B", "C"]}

    def generate_image(scene, genre, mood, style, characters, token):
        calls["image"] = (scene, characters)
        path = output_dir / "art.jpg"
        path.write_bytes(b"jpg")
        return str(path)

    monkeypatch.setattr(app.main, "stream_story", stream_story)
    monkeypatch.setattr(app.main, "analyze_chapter", analyze_chapter)
    monkeypatch.setattr(app.main, "generate_image", generate_image)
    return calls


@pytest.fixture
def chat_server(monkeypatch):
    """A local stand-in for Groq's streaming chat API, with real sockets, so timeouts are real.

    Set `server.plans` to a list with one entry per request: a list of (seconds to wait, text)
    pieces to stream. Text "STALL" means stop sending and hold the connection open.
    """
    import http.server
    import json
    import threading
    import time

    from app import llm

    stop = threading.Event()

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            plan = server.plans.pop(0)
            server.requests += 1
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for wait, text in plan:
                time.sleep(wait)
                if text == "STALL":
                    stop.wait(5)
                    return
                chunk = {"id": "x", "object": "chat.completion.chunk", "created": 0, "model": "m",
                         "choices": [{"index": 0, "delta": {"content": text}, "finish_reason": None}]}
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    server.plans, server.requests = [], 0
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(llm, "TEXT_PROVIDER", "groq")
    monkeypatch.setattr(llm, "GROQ_API_KEY", "gsk_test_not_real")
    monkeypatch.setattr(llm, "GROQ_BASE_URL", f"http://127.0.0.1:{server.server_port}/openai/v1")
    monkeypatch.setattr(llm, "TEXT_FALLBACK_MODELS", [])
    monkeypatch.setattr(llm, "STREAM_GAP_TIMEOUT_SECONDS", 0.5)
    yield server
    stop.set()
    server.shutdown()
