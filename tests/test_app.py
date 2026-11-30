import json
import types
import zipfile

import gradio as gr
import pytest

from app import llm, main
from app.llm import StoryError
from app.multimodal import build_image_prompt


def chapter(text="Once upon a time.", **overrides):
    return {"prompt": "A door in the sea", "genre": "Fantasy", "mood": "Eerie", "style": "Watercolor",
            "text": text, "image": None, "lore_used": False, **overrides}


# === Rendering ===

def test_user_text_cannot_inject_html():
    html = main.render_story([chapter(text="<script>alert(1)</script>", prompt="<img src=x onerror=alert(1)>")])
    assert "<script>" not in html and "<img src=x" not in html
    assert "&lt;script&gt;" in html


def test_chapters_are_numbered_in_roman_numerals():
    assert [main._roman(n) for n in (1, 4, 9, 14)] == ["I", "IV", "IX", "XIV"]


def test_choices_are_hidden_while_writing():
    story = {**main.new_story(), "chapters": [chapter()], "choices": ["Go north", "Go south"]}
    busy, done = main.story_view(story, phase="writing"), main.story_view(story)
    choices_box, first_choice = 5, 6
    assert busy[choices_box]["visible"] is False
    assert done[choices_box]["visible"] is True and done[first_choice]["value"] == "Go north"


# === Limits and sign-in ===

@pytest.fixture
def limited(monkeypatch):
    limits = main.DailyLimits(main.MemoryStore(), per_visitor=3, everyone=0)
    monkeypatch.setattr(main, "limits", main.GuardedLimits(limits, main.DailyLimits(main.MemoryStore(), 3, 10)))
    return limits


def test_a_visitor_over_the_limit_gets_the_gallery_link_and_no_generation(fake_models, limited):
    for _ in range(3):
        write("A door in the sea")
    fake_models.clear()
    with pytest.warns(UserWarning, match="today's 3 chapters") as warning:
        story = write("A door in the sea")
    assert main.GALLERY_URL in str(warning[0].message)
    assert story["chapters"] == [] and "messages" not in fake_models


def test_failed_chapters_do_not_count(fake_models, limited, monkeypatch):
    def failing_stream(messages, length, token, use_adapter=True, usage=None, api_key=None):
        raise StoryError("Model request timed out")
        yield

    monkeypatch.setattr(main, "stream_story", failing_stream)
    for _ in range(5):
        write("A door in the sea")
    assert limited.store.get(f"count:{limited.today()}:all", 0) == 0


def test_the_global_cap_message_says_it_applies_to_everyone(fake_models, monkeypatch):
    monkeypatch.setattr(main, "limits", main.GuardedLimits(main.DailyLimits(main.MemoryStore(), 3, 1),
                                                           main.DailyLimits(main.MemoryStore(), 3, 10)))
    write("A door in the sea")
    with pytest.warns(UserWarning, match="for everyone"):
        write("A door in the sea")


def test_a_broken_store_falls_back_to_the_containers_own_cap(fake_models, monkeypatch, caplog):
    class Broken(main.MemoryStore):
        def get(self, key, default=None):
            raise ConnectionError("store unreachable")

    guarded = main.GuardedLimits(main.DailyLimits(Broken(), 3, 60), main.DailyLimits(main.MemoryStore(), 0, 2))
    monkeypatch.setattr(main, "limits", guarded)
    with caplog.at_level("WARNING", logger="app.limits"):
        assert [len(write("A door in the sea")["chapters"]) for _ in range(2)] == [1, 1]
        with pytest.warns(UserWarning, match="for everyone"):
            assert write("A door in the sea")["chapters"] == []  # the cap still holds
    assert caplog.text.count("Limit store failed") == 1  # logged once per container


def test_sign_in_required_on_spaces(monkeypatch):
    monkeypatch.setattr(main, "REQUIRE_LOGIN", True)
    with pytest.raises(StoryError, match="Sign in"):
        main.inference_token(None, None)
    assert main.inference_token(types.SimpleNamespace(token="visitor"), None) == "visitor"


# === Writing a chapter, with fake models ===

def write(prompt, story=None, style="Watercolor", model_choice=main.FINE_TUNED):
    updates = list(main.write_chapter(prompt, "Fantasy", "Eerie", style, story or main.new_story(),
                                      None, True, "Short", model_choice))
    return updates[-1][0]  # final story state


def test_full_chapter_flow(fake_models):
    story = write("A door in the sea")
    (ch,) = story["chapters"]
    assert ch["text"].startswith("Mira opened the door.")
    assert ch["text"].endswith("The tide whispered her name.")  # unfinished sentence trimmed
    assert story["summary"] == "Mira opens a door." and story["choices"] == ["A", "B", "C"]
    assert ch["image"].endswith("art.jpg")
    assert fake_models["image"] == ("Mira at the door", [("Mira", "young girl, red hair")])
    assert ch["scene"] == "Mira at the door"


def test_next_chapter_continues_the_story(fake_models):
    story = write("", story=write("A door in the sea"))
    assert len(story["chapters"]) == 2
    assert "Mira opened the door." in fake_models["messages"][1]["content"]


def test_no_illustrations_skips_the_image(fake_models):
    assert write("A door in the sea", style=main.NO_ILLUSTRATIONS)["chapters"][0]["image"] is None


def test_text_only_server_never_illustrates(fake_models, monkeypatch):
    monkeypatch.setattr(main, "IMAGES_ENABLED", False)
    # Even if a visitor sends an art style, there is no image model to draw with.
    assert write("A door in the sea", style="Watercolor")["chapters"][0]["image"] is None
    assert "image" not in fake_models


def started_threads(monkeypatch, images_enabled):
    targets = []
    monkeypatch.setattr(main, "IMAGES_ENABLED", images_enabled)
    monkeypatch.setattr(main, "IMAGE_PROVIDER", "sd-turbo" if images_enabled else "none")
    monkeypatch.setattr(main, "configure_logging", lambda: None)
    monkeypatch.setattr(main.threading, "Thread", lambda target, daemon: types.SimpleNamespace(
        start=lambda: targets.append(target)))
    main.start_background_tasks()
    return targets


def test_text_only_server_never_loads_the_image_model(monkeypatch):
    assert main.load_image_pipeline in started_threads(monkeypatch, images_enabled=True)
    assert main.load_image_pipeline not in started_threads(monkeypatch, images_enabled=False)


def test_text_only_app_hides_the_art_style_picker(monkeypatch):
    monkeypatch.setattr(main, "IMAGES_ENABLED", False)
    (picker,) = [b for b in main.create_app().blocks.values() if getattr(b, "label", None) == "Art style"]
    assert picker.visible is False
    assert picker.value == main.NO_ILLUSTRATIONS and [c[0] for c in picker.choices] == [main.NO_ILLUSTRATIONS]


def test_refused_prompt_leaves_the_story_unchanged(fake_models):
    existing = write("A door in the sea")
    assert write("write a sex scene", story=existing) == existing


def test_failed_generation_keeps_the_previous_story(fake_models, monkeypatch):
    existing = write("A door in the sea")

    def broken_stream(messages, length, token, use_adapter=True, usage=None, api_key=None):
        yield "Half a chapter"
        raise StoryError("Model request failed")

    monkeypatch.setattr(main, "stream_story", broken_stream)
    assert write("", story=existing) == existing


def test_a_premise_is_needed_to_start(fake_models):
    assert write("")["chapters"] == []


def test_protagonist_keeps_the_same_look_across_chapters(fake_models, monkeypatch):
    # Chapter 2's analysis describes Lira differently; the look set in chapter 1 must win, and both
    # pictures must use it.
    replies = iter([
        json.dumps({"main_character": {"name": "Lira", "kind": "young traveller", "hair": "copper hair"},
                    "scene": "Lira finds a wreck.", "scene_characters": ["Lira"]}),
        json.dumps({"main_character": {"name": "Lira", "kind": "old queen", "hair": "white hair"},
                    "scene": "Lira rides on.", "scene_characters": ["Lira"]}),
    ])
    monkeypatch.setattr(llm, "stream_chat", lambda *a, **k: iter([next(replies)]))
    monkeypatch.setattr(main, "analyze_chapter", llm.analyze_chapter)
    pictures = []
    monkeypatch.setattr(main, "generate_image", lambda scene, g, m, s, characters, t: pictures.append(characters))

    story = write("", story=write("A wreck on the road"))
    assert story["cast"]["Lira"] == "young traveller, copper hair"
    assert pictures == [[("Lira", "young traveller, copper hair")]] * 2
    assert "Lira: young traveller, copper hair" in fake_models["messages"][0]["content"]  # the writer sees it too


def test_picture_uses_a_stand_in_never_a_bare_name(fake_models, monkeypatch):
    def analyze(text, summary, cast, token, usage=None, api_key=None):
        return {"summary": "", "cast": {}, "scene": "Lira kneels by the wreck.", "scene_characters": ["Lira"],
                "choices": [], "stand_ins": {"Lira": "woman"}}

    prompts = []
    monkeypatch.setattr(main, "analyze_chapter", analyze)
    monkeypatch.setattr(main, "generate_image",
                        lambda scene, g, m, s, characters, t: prompts.append(build_image_prompt(scene, g, m, s, characters)))
    write("A wreck on the road")
    assert "a woman kneels by the wreck." in prompts[0] and "Lira" not in prompts[0]


def test_failed_illustration_keeps_the_chapter_with_a_friendly_message(fake_models, monkeypatch, caplog):
    def broken_image(*args):
        raise RuntimeError("CUDA out of memory at /root/app/secret_path.py")

    warnings = []
    monkeypatch.setattr(main, "generate_image", broken_image)
    monkeypatch.setattr(main.gr, "Warning", warnings.append)
    story = write("A door in the sea")
    assert story["chapters"][0]["text"] and story["chapters"][0]["image"] is None
    assert warnings == ["The illustration couldn't be drawn this time. The story continues!"]
    # The raw error goes to the server log, never to the visitor.
    assert "CUDA out of memory" in caplog.text


def test_failed_analysis_still_gives_a_usable_chapter(fake_models, monkeypatch):
    def broken_analysis(*args, **kwargs):
        raise TimeoutError("[Errno 60] Operation timed out")

    monkeypatch.setattr(main, "analyze_chapter", broken_analysis)
    *_, last = main.write_chapter("A door in the sea", "Fantasy", "Eerie", "Watercolor", main.new_story(), None,
                                  True, "Short")
    story, button, choices_box = last[0], last[4], last[5]
    assert story["chapters"][0]["text"] and story["choices"] == []
    assert story["chapters"][0]["image"]  # drawn from the chapter's first sentences instead of a scene
    assert button["interactive"] is True and choices_box["visible"] is False  # the visitor types the next step
    # And the next chapter can be written from there.
    *_, last = main.write_chapter("Follow the tide", "Fantasy", "Eerie", "Watercolor", story, None, True, "Short")
    assert len(last[0]["chapters"]) == 2


def test_progress_text_shows_while_writing_and_drawing(fake_models):
    pages = [update[1] for update in main.write_chapter("A door in the sea", "Fantasy", "Eerie", "Watercolor",
                                                        main.new_story(), None, True, "Short")]
    assert "Writing chapter I… usually" in pages[0]  # shown before the first words arrive
    assert any("Drawing the illustration… usually" in page for page in pages)
    assert "usually" not in pages[-1]  # gone once the chapter is finished


def test_wait_estimates_follow_real_timings():
    wait = main.WaitEstimate(30)
    assert wait.describe() == "about 30 seconds"  # the measured default, before any timings
    for seconds in (4, 5, 6):
        wait.record(seconds)
    assert wait.describe() == "a few seconds"
    for seconds in (140, 150, 160, 170):
        wait.record(seconds)
    assert wait.describe() == "about 2 minutes"



def test_story_model_choice_reaches_the_generator(fake_models, monkeypatch):
    monkeypatch.setattr(main, "ADAPTER_REPO", "someone/adapter")
    tuned = write("A door in the sea")
    assert fake_models["use_adapter"] is True and tuned["chapters"][0]["model"] == "fine-tuned"
    base = write("A door in the sea", model_choice=main.BASE_MODEL)
    assert fake_models["use_adapter"] is False and base["chapters"][0]["model"] == "base"
    assert "base" in main.render_story(base["chapters"])


# === Lore upload and export ===

def test_lore_upload_reports_loaded_and_skipped_files(tmp_path):
    good, bad = tmp_path / "world.txt", tmp_path / "notes.docx"
    good.write_text("The queen cannot lie.", encoding="utf-8")
    bad.write_bytes(b"x")
    lore, status = main.process_lore([str(good), str(bad)])
    assert lore.chunks == ["The queen cannot lie."]
    assert status.startswith("Loaded 1 file, 1 passage.") and "notes.docx" in status


def test_export_contains_story_summary_cast_and_images(fake_models):
    path = main.export_story(write("A door in the sea"))["value"]
    with zipfile.ZipFile(path) as zf:
        markdown = zf.read("story.md").decode()
        assert "images/chapter_1.jpg" in zf.namelist()
    assert "## Chapter I" in markdown and "Mira opened the door." in markdown
    assert "## The story so far" in markdown and "**Mira**" in markdown


def test_simultaneous_exports_do_not_overwrite_each_other(fake_models):
    # Two visitors exporting in the same second must get separate files.
    story = write("A door in the sea")
    assert main.export_story(story)["value"] != main.export_story(story)["value"]


def test_nothing_to_export_is_an_error():
    with pytest.raises(gr.Error):
        main.export_story(main.new_story())


# === Smoke test ===

def test_the_app_builds():
    assert isinstance(main.create_app(), gr.Blocks)


# === Input limits ===

def test_overlong_premise_is_refused(fake_models):
    assert write("x" * (main.MAX_PROMPT_CHARS + 1))["chapters"] == []


def test_only_the_first_lore_files_are_used(tmp_path):
    paths = []
    for i in range(main.MAX_LORE_FILES + 2):
        path = tmp_path / f"part{i}.txt"
        path.write_text(f"fact number {i}", encoding="utf-8")
        paths.append(str(path))
    lore, status = main.process_lore(paths)
    assert len(lore.sources) == main.MAX_LORE_FILES
    assert f"only the first {main.MAX_LORE_FILES} files are used" in status


def test_oversized_lore_file_is_skipped(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "MAX_LORE_FILE_MB", 0.001)  # ~1 KB
    big, small = tmp_path / "big.txt", tmp_path / "small.txt"
    big.write_text("word " * 1000, encoding="utf-8")
    small.write_text("The queen cannot lie.", encoding="utf-8")
    lore, status = main.process_lore([str(big), str(small)])
    assert lore.sources == ["small.txt"] and "big.txt: larger than" in status


def test_lore_is_capped_at_the_word_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "MAX_LORE_WORDS", 50)
    path = tmp_path / "long.txt"
    path.write_text(" ".join(f"w{i}" for i in range(200)), encoding="utf-8")
    lore, status = main.process_lore([str(path)])
    assert sum(len(c.split()) for c in lore.chunks) <= 50 + 30  # word cap plus chunk overlap
    assert "only the first 50 words are used" in status


# === First-visit helpers: sample world and example story ===

def test_sample_world_loads_lore_and_a_premise_from_it():
    lore, status, use_lore, premise, *_ = main.load_sample_world()
    assert lore is not None and use_lore
    assert "Loaded 2 files" in status
    # The premise names things only the sample lore explains, so the lore visibly matters.
    assert "Mount Ardent" in premise and "moon bread" in premise


def test_example_story_loads_with_its_pictures_and_can_be_continued():
    story, *_ = out = main.load_showcase()
    assert len(story["chapters"]) == 3
    assert all(c["lore_used"] for c in story["chapters"])
    images = [c["image"] for c in story["chapters"]]
    assert all(img and main.Path(img).is_file() for img in images)
    assert story["choices"], "the example should end with choices to continue from"
    assert out[-5] is not None  # its world is loaded too
