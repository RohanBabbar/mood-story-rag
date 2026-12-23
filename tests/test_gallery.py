"""The static gallery: verified numbers only, no unprompted contact with the live app, labelled stories."""
import json
import re

import pytest
from PIL import Image

from app import main
from app.events import EventLog
from scripts import build_gallery, make_gallery

LIVE = "https://rohanbabbar913--mood-story-web.us-east.modal.run"


@pytest.fixture
def docs(tmp_path):
    (tmp_path / "stories").mkdir()
    (tmp_path / "site.json").write_text(json.dumps({"live_url": LIVE, "goatcounter": ""}))
    return tmp_path


def page(docs):
    return build_gallery.build(docs)


def shown(html):
    """The page's text as a browser displays it: tags dropped, entities like &#x27; decoded."""
    from html.parser import HTMLParser

    class Text(HTMLParser):
        def __init__(self):
            super().__init__()
            self.parts, self.alts, self.tags = [], [], []

        def handle_starttag(self, tag, attrs):
            self.tags.append(tag)
            self.alts += [v for k, v in attrs if k == "alt"]

        def handle_data(self, data):
            self.parts.append(data)

    parser = Text()
    parser.feed(html)
    shown.alts, shown.tags = parser.alts, parser.tags
    return "".join(parser.parts)


def test_results_come_from_the_eval_files_and_show_bm25_winning_at_4(docs):
    html = page(docs)
    numbers = build_gallery.results()
    assert (numbers["app@4"], numbers["random@4"], numbers["bm25@4"]) == ("83%", "29%", "87%")
    assert (numbers["app@1"], numbers["bm25@1"]) == ("57%", "40%")
    assert (numbers["copied_before"], numbers["copied_after"]) == ("1.3%", "0.1%")
    for value in ("83%", "29%", "87%", "57%", "40%", "1.3%", "0.1%"):
        assert value in html
    assert "BM25 keyword search <strong>87%</strong>" in html  # the higher number is the one in bold
    assert "slightly more often than this app" in html
    assert re.search(r"measured on Llama-3\.2-3B[\w-]*, not on the live", html)


def test_no_claims_the_project_does_not_make(docs):
    text = page(docs).lower()
    for claim in ("fine-tun", "finetun", "agentic", "lora", "state-of-the-art"):
        assert claim not in text


def test_the_test_count_is_never_hardcoded_only_the_ci_badge(docs):
    html = page(docs)
    assert build_gallery.CI_BADGE in html
    assert not re.search(r"\d+\s+(tests|passing|passed)", html)


def test_the_live_app_is_only_a_link_with_a_ref_tag(docs):
    html = page(docs)
    assert html.count("modal.run") == 1
    assert f'href="{LIVE}/?ref=gallery"' in html
    # Nothing that would fetch or warm up the live app before a click.
    assert not re.search(r'rel="[^"]*(prefetch|prerender|preconnect|dns-prefetch|preload)', html)
    assert "speculationrules" not in html and "fetch(" not in html


def test_the_content_policy_blocks_any_other_connection(docs):
    policy = build_gallery.content_policy("")
    assert "default-src 'self'" in policy and "connect-src 'none'" in policy and "script-src 'none'" in policy
    assert "modal" not in policy


def test_goatcounter_is_a_commented_placeholder_until_a_code_is_set(docs):
    html = page(docs)
    assert "<!-- GoatCounter" in html
    assert "<script" not in re.sub(r"<!--.*?-->", "", html, flags=re.DOTALL)  # only inside the comment
    (docs / "site.json").write_text(json.dumps({"live_url": LIVE, "goatcounter": "moodstory"}))
    html = page(docs)
    assert '<script data-goatcounter="https://moodstory.goatcounter.com/count" async' in html
    assert "connect-src https://moodstory.goatcounter.com" in html


def test_a_bad_goatcounter_code_is_refused(docs):
    (docs / "site.json").write_text(json.dumps({"live_url": LIVE, "goatcounter": '"><script>'}))
    with pytest.raises(ValueError):
        page(docs)


def test_the_banner_and_the_demo_video_fallbacks(docs):
    html = page(docs)
    assert "Live generation may be offline when free credit runs out" in html
    assert html.index('type="video/webm"') < html.index('type="video/mp4"') < html.index('src="demo.gif"')


def test_the_generator_writes_labelled_stories_with_lazy_webp_pictures(docs, tmp_path):
    picture = tmp_path / "art.jpg"
    Image.new("RGB", (768, 512), "teal").save(picture)
    story = {"chapters": [
        {"prompt": "A door", "text": "Mira opened the door.\nThe <b>sea</b> poured in.", "image": str(picture),
         "scene": "Mira at a door in the sea"},
        {"prompt": "Follow the tide", "text": "She followed it.", "image": None},
    ]}
    record = make_gallery.save_story("02-door", "The door", "A door in the sea", "Fantasy", "Eerie",
                                     ["veyra.md"], story, "2026-11-30", out=docs / "stories")
    assert record["pre_generated"] is True and record["generated"] == "2026-11-30"
    assert set(record["models"]) == {"story", "analysis", "pictures"}
    assert Image.open(docs / "stories" / "02-door" / "chapter_1.webp").format == "WEBP"
    html = page(docs)
    assert ('<img src="stories/02-door/chapter_1.webp" alt="Illustration: Mira at a door in the sea" '
            'loading="lazy"') in html
    assert "Pre-generated 2026-11-30" in html and "story " + record["models"]["story"] in html
    assert "&lt;b&gt;sea&lt;/b&gt;" in html  # story text is escaped, never markup
    assert '<p class="direction">Follow the tide</p>' in html


def test_gallery_lore_is_only_the_repos_own_sample_world():
    assert make_gallery.SAMPLE_LORE_NAMES == ["qasr-amun.md", "veyra.md"]
    for *_, uses_lore in make_gallery.STORIES:
        assert isinstance(uses_lore, bool)


def test_the_committed_page_is_up_to_date():
    # docs/index.html is generated; rebuilding must not change it.
    committed = (build_gallery.DOCS / "index.html").read_text()
    assert build_gallery.render_page(build_gallery.load_stories(build_gallery.DOCS / "stories"),
                                     json.loads((build_gallery.DOCS / "site.json").read_text()),
                                     build_gallery.results()) == committed


# --- make_gallery's run: retries, resuming, and labels from the usage log ---

@pytest.fixture
def run(fake_models, monkeypatch, tmp_path):
    """The app's real write_chapter with fake models, a real event log, and a 1-chapter-per-visitor limit."""
    log = EventLog(tmp_path / "events")
    monkeypatch.setattr(main, "events", log)
    monkeypatch.setattr(main, "limits", main.GuardedLimits(main.DailyLimits(main.MemoryStore(), 1, 0),
                                                           main.DailyLimits(main.MemoryStore(), 1, 10)))
    monkeypatch.setattr(main.gr, "Warning", lambda message: None)

    def picture(scene, genre, mood, style, characters, token):
        path = tmp_path / f"art-{len(list(tmp_path.glob('art-*')))}.jpg"
        Image.new("RGB", (64, 64), "teal").save(path)
        return str(path)

    monkeypatch.setattr(main, "generate_image", picture)
    sleeps = []
    return {"log": log, "sleeps": sleeps, "sleep": sleeps.append, "progress": tmp_path / "progress"}


def failing_stories(monkeypatch, failures):
    """The story model drops the connection `failures` times, then works as the fake does."""
    working = main.stream_story
    left = [failures]

    def stream(messages, length, token, use_adapter=True, usage=None, api_key=None):
        if left[0]:
            left[0] -= 1
            usage["model"] = "gpt-oss-120b"
            raise ConnectionResetError("[Errno 54] Connection reset by peer")
        yield from working(messages, length, token, use_adapter, usage, api_key)

    monkeypatch.setattr(main, "stream_story", stream)


def events(log):
    return [e["event"] for e in make_gallery.read_events(log)]


def test_a_failed_chapter_is_retried_and_counted_and_logged_once(run, monkeypatch):
    failing_stories(monkeypatch, 2)
    story = make_gallery.write_chapter("A door", main.new_story(), "Fantasy", "Eerie", None, run["sleep"])
    assert len(story["chapters"]) == 1
    assert run["sleeps"] == list(make_gallery.BACKOFF_SECONDS)
    assert events(run["log"]) == ["chapter_failed", "chapter_failed", "chapter_ok", "analysis"]
    # The limit is 1 chapter: had a failed attempt counted, the third would have been refused. And the
    # one success did count, so the next chapter is refused now.
    *_, last = main.write_chapter("More", "Fantasy", "Eerie", "Watercolor", story, None, False, "Short")
    assert len(last[0]["chapters"]) == 1 and events(run["log"])[-1] == "limit_hit"


def test_after_three_failures_it_stops_and_leaves_the_story_untouched(run, monkeypatch):
    failing_stories(monkeypatch, 3)
    with pytest.raises(SystemExit, match="failed 3 times"):
        make_gallery.write_chapter("A door", main.new_story(), "Fantasy", "Eerie", None, run["sleep"])
    assert events(run["log"]) == ["chapter_failed"] * 3


def test_a_failed_analysis_continues_with_a_generic_next_step(run, monkeypatch):
    def broken_analysis(*args, **kwargs):
        raise TimeoutError("[Errno 60] Operation timed out")

    monkeypatch.setattr(main, "limits", main.GuardedLimits(main.DailyLimits(main.MemoryStore(), 0, 0),
                                                           main.DailyLimits(main.MemoryStore(), 0, 10)))
    monkeypatch.setattr(main, "analyze_chapter", broken_analysis)
    story, usage_log = make_gallery.write_story("09-door", "A door", "Fantasy", "Eerie", None, run["log"],
                                                run["progress"], run["sleep"])
    assert [c["prompt"] for c in story["chapters"]] == ["A door"] + [make_gallery.GENERIC_NEXT_STEP] * 2
    assert run["sleeps"] == []  # the chapters themselves worked; nothing was retried
    assert [c["analysis_model"] for c in usage_log] == [None] * 3


def test_a_run_that_fails_part_way_resumes_without_rewriting_finished_chapters(run, monkeypatch):
    monkeypatch.setattr(main, "limits", main.GuardedLimits(main.DailyLimits(main.MemoryStore(), 0, 0),
                                                           main.DailyLimits(main.MemoryStore(), 0, 10)))
    working, calls = main.stream_story, []

    def stream(messages, length, token, use_adapter=True, usage=None, api_key=None):
        calls.append(messages[-1]["content"])
        if 2 <= len(calls) <= 4:  # every attempt at chapter 2 fails in the first run
            raise ConnectionResetError("[Errno 54] Connection reset by peer")
        yield from working(messages, length, token, use_adapter, usage, api_key)

    monkeypatch.setattr(main, "stream_story", stream)
    with pytest.raises(SystemExit, match="resumes"):
        make_gallery.write_story("09-door", "A door", "Fantasy", "Eerie", None, run["log"], run["progress"],
                                 run["sleep"])
    saved, _ = make_gallery.load_progress("09-door", run["progress"])
    assert len(saved["chapters"]) == 1 and saved["chapters"][0]["image"].startswith(str(run["progress"]))

    story, usage_log = make_gallery.write_story("09-door", "A door", "Fantasy", "Eerie", None, run["log"],
                                                run["progress"], run["sleep"])
    assert len(calls) == 6  # 1 + 3 failed attempts + chapters 2 and 3: chapter 1 was never paid for twice
    assert len(story["chapters"]) == 3 and story["chapters"][0]["text"] == saved["chapters"][0]["text"]
    assert [c["chapter"] for c in usage_log] == [1, 2, 3]
    assert events(run["log"]).count("chapter_ok") == 3 and events(run["log"]).count("chapter_failed") == 3


def test_labels_and_token_counts_come_from_the_usage_log(run, monkeypatch, tmp_path):
    monkeypatch.setattr(main, "limits", main.GuardedLimits(main.DailyLimits(main.MemoryStore(), 0, 0),
                                                           main.DailyLimits(main.MemoryStore(), 0, 10)))
    story, usage_log = make_gallery.write_story("09-door", "A door", "Fantasy", "Eerie", None, run["log"],
                                                run["progress"], run["sleep"])
    assert usage_log[0] == {"chapter": 1, "story_model": "gpt-oss-120b", "story_model_source": None,
                            "story_tokens": 1310, "analysis_model": "gpt-oss-20b", "analysis_model_source": None,
                            "analysis_tokens": 1000, "failed_attempts": 0}
    labels = make_gallery.labels_from(usage_log)
    assert labels["story"] == "gpt-oss-120b" and labels["analysis"] == "gpt-oss-20b"
    mixed = [*usage_log, {**usage_log[0], "story_model": "gpt-oss-20b"}]
    assert make_gallery.labels_from(mixed)["story"] == "gpt-oss-120b + gpt-oss-20b"  # a fallback is never hidden
    record = make_gallery.save_story("09-door", "Door", "A door", "Fantasy", "Eerie", [], story, "2026-11-30",
                                     out=tmp_path / "stories", labels=labels, usage_log=usage_log)
    assert record["models"]["story"] == "gpt-oss-120b" and record["usage_log"] == usage_log


def test_stories_without_a_usage_log_are_written_again(tmp_path, monkeypatch):
    monkeypatch.setattr(make_gallery, "DOCS", tmp_path)
    folder = tmp_path / "stories" / "01-moon-bread"
    folder.mkdir(parents=True)
    (folder / "story.json").write_text(json.dumps({"title": "old"}))
    assert make_gallery.needs_writing("01-moon-bread")
    (folder / "story.json").write_text(json.dumps({"title": "new", "usage_log": []}))
    assert not make_gallery.needs_writing("01-moon-bread")
    assert make_gallery.needs_writing("01-moon-bread", force=True)
    assert make_gallery.needs_writing("02-missing")


def test_a_stalled_chapter_is_retried_by_the_gallery_run(run, monkeypatch, chat_server):
    from app import llm

    monkeypatch.setattr(main, "stream_story", llm.stream_story)  # the real Groq client, against the local server
    chat_server.plans = [[(0, "Mira opened"), (0, "STALL")], [(0, "Mira opened the door. The sea came in.")]]
    story = make_gallery.write_chapter("A door", main.new_story(), "Fantasy", "Eerie", None, run["sleep"])
    assert story["chapters"][0]["text"] == "Mira opened the door. The sea came in."
    assert chat_server.requests == 2 and run["sleeps"] == [make_gallery.BACKOFF_SECONDS[0]]
    assert events(run["log"]) == ["chapter_failed", "chapter_ok", "analysis"]
    ok = make_gallery.read_events(run["log"])[1]
    assert (ok["model"], ok["model_source"]) == ("m", "response")  # the local server's reply says "m"


def logged_story(docs, folder, sources):
    """A story with a usage log whose chapters' models came from `sources` ("response"/"requested")."""
    usage_log = [{"chapter": n, "story_model": model, "story_model_source": source, "story_tokens": 1,
                  "analysis_model": "openai/gpt-oss-20b", "analysis_model_source": source, "analysis_tokens": 1,
                  "failed_attempts": 0}
                 for n, (model, source) in enumerate(sources, 1)]
    story = {"chapters": [{"prompt": f"Step {n}", "text": f"Chapter {n}.", "image": None}
                          for n in range(1, len(sources) + 1)]}
    return make_gallery.save_story(folder, "Door", "A door", "Fantasy", "Eerie", [], story, "2026-12-01",
                                   out=docs / "stories", labels={"story": "x", "analysis": "y", "pictures": "z"},
                                   usage_log=usage_log)


def test_each_chapter_shows_the_models_from_its_usage_log(docs):
    record = logged_story(docs, "02-door", [("openai/gpt-oss-120b", "response"), ("qwen/qwen3.8-27b", "response")])
    assert record["model_source"] == "response"
    html = page(docs)
    assert "story openai/gpt-oss-120b, analysis openai/gpt-oss-20b</p>" in html
    assert "story qwen/qwen3.8-27b, analysis openai/gpt-oss-20b</p>" in html  # the fallback chapter, named
    assert build_gallery.REQUESTED_NOTE not in html  # every model here came from Groq's response


def test_requested_models_are_never_shown_as_reported(docs):
    record = logged_story(docs, "02-door", [("gpt-oss-120b", "response"), ("gpt-oss-20b", "requested")])
    assert record["model_source"] == "requested"  # one requested ID is enough to mark the story
    html = page(docs)
    note = build_gallery.REQUESTED_NOTE
    assert html.count(note) == 1 and f"analysis y (story and analysis: {note})" in html  # once, on the summary line
    # Chapter 2 matches the story, so plain IDs; chapter 1 came from the response, which differs, so it says so.
    assert "story gpt-oss-20b, analysis openai/gpt-oss-20b</p>" in html
    assert ("story gpt-oss-120b (ID from the provider's response), "
            "analysis openai/gpt-oss-20b (ID from the provider's response)") in shown(html)


def test_a_wholly_requested_story_has_one_note_and_plain_chapter_lines(docs):
    logged_story(docs, "02-door", [("gpt-oss-120b", "requested"), ("gpt-oss-20b", "requested")])
    html = page(docs)
    assert html.count(build_gallery.REQUESTED_NOTE) == 1
    assert "story gpt-oss-120b, analysis openai/gpt-oss-20b</p>" in html
    assert "story gpt-oss-20b, analysis openai/gpt-oss-20b</p>" in html


def test_old_logs_without_a_source_follow_the_storys_marking(docs):
    story = {"folder": "02-door", "model_source": "requested",
             "usage_log": [{"chapter": 1, "story_model": "gpt-oss-120b", "analysis_model": None}]}
    assert build_gallery.chapter_models(story, 1) == "story gpt-oss-120b, analysis: not recorded"
    assert build_gallery.chapter_models({"folder": "x"}, 1) == ""  # no usage log, no per-chapter line


def test_quotes_and_ampersands_display_as_written_and_markup_stays_text(docs, tmp_path):
    tricky = """Imen's "glass" hound & the <b>sea</b> > 3 < 4"""
    picture = tmp_path / "art.jpg"
    Image.new("RGB", (64, 64), "teal").save(picture)
    story = {"chapters": [{"prompt": "x", "text": tricky, "image": str(picture), "scene": tricky}]}
    make_gallery.save_story("02-tricky", tricky, tricky, "Fantasy", "Eerie", [], story, "2026-12-01",
                            out=docs / "stories")
    html = page(docs)
    text = shown(html)
    assert text.count(tricky) == 3  # title, premise and chapter text, each exactly as written
    assert f"Illustration: {tricky}" in shown.alts
    assert "b" not in shown.tags  # the <b> stayed text: escaped once, never markup
    assert "&amp;#x27;" not in html and "&amp;amp;" not in html and "&amp;quot;" not in html  # never twice
