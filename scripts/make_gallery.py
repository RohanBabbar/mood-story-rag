"""Write the pre-generated stories for the static gallery (docs/stories/), then rebuild the page.

Each story runs the app's own pipeline, like scripts/make_showcase.py: the premise first, then the
first suggested choice for every later chapter (or a generic "continue" if the analysis call gave
none). Lore is only this repo's own sample world (data/sample_lore/), or none. Pictures are saved as
WebP.

Every label is backed by the app's own usage log: the models shown are the ones that answered, and
each story.json keeps the per-chapter token counts. A story without that log is written again.

This spends Groq tokens, so it skips finished stories unless --force is given. Each finished
chapter is saved in .gallery-progress/, so a run that fails part-way resumes from there instead of
paying for those chapters again. A failed chapter is retried up to twice, after a pause; the app
counts and logs only chapters that succeed, so retries are never counted twice. Run from the
project root:
    python -m scripts.make_gallery                  # every missing story
    python -m scripts.make_gallery --only bell-map  # one story
"""
import argparse
import json
import re
import shutil
import time
from datetime import UTC, datetime
from pathlib import Path

from PIL import Image

from app import main
from app.config import ANALYSIS_MODEL, IMAGE_MODEL, TEXT_MODEL
from app.events import EventLog
from scripts.build_gallery import DOCS, ROOT, build

CHAPTERS = 3
ART_STYLE = "Storybook painting"
LENGTH = "Medium"
SAMPLE_LORE_NAMES = [p.name for p in main.SAMPLE_LORE]
PROGRESS = ROOT / ".gallery-progress"  # finished chapters of unfinished stories; not committed
BACKOFF_SECONDS = (10, 30)  # the pause before each retry; two retries in all
GENERIC_NEXT_STEP = "Continue the story from where the last chapter ended."

# (folder, title, premise, genre, mood, uses the sample lore). Folders sort in page order.
STORIES = [
    ("01-moon-bread", "A song for the moon bread", *main.SAMPLE_PREMISE, True),
    ("02-bell-map", "The map with one door too many",
     ("Prince Aldric finds a map in his secret room that shows a door under the silent bell tower, "
     "a door no other map has ever shown."), "Mystery", "Hopeful", True),
    ("03-glass-hound", "A memory for the Glass Hound",
     ("Princess Imen falls asleep in the Sunken Galleries and wakes with a stranger's memories, "
     "and the Glass Hound is following her."), "Fantasy", "Eerie", True),
    ("04-lantern-wish", "A lantern that crossed the sea",
     ("On the Night of Lanterns, a Veyran lantern drifts all the way to Qasr-Amun during the Feast of "
     "Mirrors, still carrying its wish written in honey."), "Drama", "Bittersweet", True),
    ("05-lighthouse-door", "The door at the bottom of the sea",
     main.IDEAS[0][0], main.IDEAS[0][1], main.IDEAS[0][2], False),
]


def short(model):
    return model.split("/")[-1]


def models():
    return {"story": short(TEXT_MODEL), "analysis": short(ANALYSIS_MODEL), "pictures": short(IMAGE_MODEL)}


def save_story(folder, title, premise, genre, mood, lore_names, story, generated, out=DOCS / "stories",
               labels=None, usage_log=None):
    """Write one story in the gallery's format, with its pictures as WebP.

    `labels` are the models that answered (from the usage log); `usage_log` is its per-chapter record.
    """
    target = out / folder
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True)
    chapters = []
    for n, chapter in enumerate(story["chapters"], 1):
        image = None
        if chapter.get("image"):
            image = f"chapter_{n}.webp"
            Image.open(chapter["image"]).convert("RGB").save(target / image, "WEBP", quality=80, method=6)
        first_sentence = re.split(r"(?<=[.!?])\s", chapter["text"].strip(), maxsplit=1)[0][:160]
        chapters.append({
            "direction": chapter["prompt"] if n > 1 else "",
            "text": chapter["text"],
            "image": image,
            "alt": f"Illustration: {chapter['scene']}" if chapter.get("scene") else
                   f"Illustration for chapter {n}: {first_sentence}",
        })
    record = {"title": title, "premise": premise, "genre": genre, "mood": mood, "lore": lore_names,
              "generated": generated, "models": labels or models(), "pre_generated": True, "chapters": chapters}
    if usage_log is not None:
        # "response" only if every model on the story came from the provider's response.
        sources = {c.get(f"{role}_model_source") for c in usage_log for role in ("story", "analysis")
                   if c.get(f"{role}_model")}
        record["model_source"] = "response" if sources == {"response"} else "requested"
        record["usage_log"] = usage_log
    (target / "story.json").write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n")
    return record


def read_events(log):
    return [json.loads(line) for line in log.path.read_text().splitlines()] if log.path.exists() else []


def write_chapter(prompt, story, genre, mood, lore, sleep=time.sleep):
    """One chapter through the app's own pipeline, retried after a pause if it fails.

    The app counts a chapter against the limits and logs chapter_ok only once its text has arrived,
    and a failed attempt leaves the story untouched, so a retry can't count or log a chapter twice.
    """
    for attempt in range(len(BACKOFF_SECONDS) + 1):
        *_, last = main.write_chapter(prompt, genre, mood, ART_STYLE, story, lore, lore is not None, LENGTH)
        if len(last[0]["chapters"]) == len(story["chapters"]) + 1:
            return last[0]
        if attempt < len(BACKOFF_SECONDS):
            print(f"  attempt {attempt + 1} failed; retrying in {BACKOFF_SECONDS[attempt]} s", flush=True)
            sleep(BACKOFF_SECONDS[attempt])
    raise SystemExit(f"chapter {len(story['chapters']) + 1} failed {attempt + 1} times; finished chapters are "
                     f"saved in {PROGRESS}, so running again resumes from there")


def chapter_usage(n, events):
    """The usage-log record of one chapter: who wrote and analysed it, and the tokens each used."""
    def first(kind):
        return next((e for e in events if e["event"] == kind), {})

    ok, analysis = first("chapter_ok"), first("analysis")
    return {"chapter": n, "story_model": ok.get("model"), "story_model_source": ok.get("model_source"),
            "story_tokens": ok.get("total_tokens"), "analysis_model": analysis.get("model"),
            "analysis_model_source": analysis.get("model_source"), "analysis_tokens": analysis.get("total_tokens"),
            "failed_attempts": sum(e["event"] == "chapter_failed" for e in events)}


def labels_from(usage_log):
    """The models shown on the page, taken from what actually answered (" + " if it varied)."""
    def used(key):
        return " + ".join(sorted({c[key] for c in usage_log if c[key]})) or "not recorded"

    return {"story": used("story_model"), "analysis": used("analysis_model"), "pictures": short(IMAGE_MODEL)}


def save_progress(folder, story, usage_log, progress=PROGRESS):
    """Keep finished chapters (and copies of their pictures) so a failed run can resume."""
    target = progress / folder
    target.mkdir(parents=True, exist_ok=True)
    for n, chapter in enumerate(story["chapters"], 1):
        if chapter.get("image") and Path(chapter["image"]).parent != target:
            copy = target / f"chapter_{n}{Path(chapter['image']).suffix}"
            shutil.copyfile(chapter["image"], copy)
            chapter["image"] = str(copy)
    (target / "progress.json").write_text(json.dumps({"story": story, "usage_log": usage_log}, ensure_ascii=False))


def load_progress(folder, progress=PROGRESS):
    path = progress / folder / "progress.json"
    if not path.exists():
        return main.new_story(), []
    saved = json.loads(path.read_text())
    return saved["story"], saved["usage_log"]


def write_story(folder, premise, genre, mood, lore, log, progress=PROGRESS, sleep=time.sleep):
    story, usage_log = load_progress(folder, progress)
    if story["chapters"]:
        print(f"  resuming after chapter {len(story['chapters'])}", flush=True)
    while len(story["chapters"]) < CHAPTERS:
        n = len(story["chapters"]) + 1
        prompt = premise if n == 1 else (story["choices"] or [GENERIC_NEXT_STEP])[0]
        before = len(read_events(log))
        story = write_chapter(prompt, story, genre, mood, lore, sleep)
        usage_log.append(chapter_usage(n, read_events(log)[before:]))
        save_progress(folder, story, usage_log, progress)
        used = usage_log[-1]
        print(f"  chapter {n}: {len(story['chapters'][-1]['text'].split())} words, "
              f"{used['story_model']} {used['story_tokens']} tokens, "
              f"{used['analysis_model']} {used['analysis_tokens']} tokens", flush=True)
    return story, usage_log


def print_tokens(usage_logs):
    totals = {}
    for usage_log in usage_logs:
        for c in usage_log:
            for model, tokens in ((c["story_model"], c["story_tokens"]), (c["analysis_model"], c["analysis_tokens"])):
                if model:
                    totals[model] = totals.get(model, 0) + (tokens or 0)
    print("Groq tokens used:", totals or "none reported", f"(total {sum(totals.values())})")


def needs_writing(folder, force=False):
    """Missing, forced, or written before stories carried their usage log."""
    path = DOCS / "stories" / folder / "story.json"
    return force or not path.exists() or "usage_log" not in json.loads(path.read_text())


def main_(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", help="folder name without its number, e.g. bell-map")
    parser.add_argument("--force", action="store_true", help="rewrite stories that already exist")
    args = parser.parse_args(argv)
    todo = [s for s in STORIES if (not args.only or s[0].split("-", 1)[1] == args.only) and needs_writing(s[0], args.force)]
    if not todo:
        print("Nothing to do: every story exists (use --force to rewrite).")
        return
    # The app's own usage log, kept beside the progress files (never committed).
    log = EventLog(PROGRESS / "events")
    main.events = log
    main.start_background_tasks()
    lore = main.load_sample_world()[0]
    today = datetime.now(UTC).date().isoformat()
    usage_logs = []
    for folder, title, premise, genre, mood, uses_lore in todo:
        print(f"{folder}: {title}", flush=True)
        story, usage_log = write_story(folder, premise, genre, mood, lore if uses_lore else None, log)
        save_story(folder, title, premise, genre, mood, SAMPLE_LORE_NAMES if uses_lore else [], story, today,
                   labels=labels_from(usage_log), usage_log=usage_log)
        shutil.rmtree(PROGRESS / folder)  # finished: its chapters are in docs/stories now
        usage_logs.append(usage_log)
    print_tokens(usage_logs)
    build()
    print(f"rebuilt {DOCS / 'index.html'}")


if __name__ == "__main__":
    main_()
