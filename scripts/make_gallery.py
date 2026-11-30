"""Write the pre-generated stories for the static gallery (docs/stories/), then rebuild the page.

Each story runs the app's own pipeline, like scripts/make_showcase.py: the premise first, then the
first suggested choice for every later chapter. Lore is only this repo's own sample world
(data/sample_lore/), or none. Pictures are saved as WebP. This spends Groq tokens, so it skips
stories that already exist unless --force is given. Run from the project root:
    python -m scripts.make_gallery                  # every missing story
    python -m scripts.make_gallery --only bell-map  # one story
    python -m scripts.make_gallery --import-showcase  # copy the app's example story in (no Groq calls)
"""
import argparse
import json
import re
import shutil
import tempfile
from datetime import UTC, datetime
from pathlib import Path

from PIL import Image

from app import main
from app.config import ANALYSIS_MODEL, IMAGE_MODEL, TEXT_MODEL
from app.events import EventLog
from scripts.build_gallery import DOCS, build

CHAPTERS = 3
ART_STYLE = "Storybook painting"
LENGTH = "Medium"
SAMPLE_LORE_NAMES = [p.name for p in main.SAMPLE_LORE]

# (folder, title, premise, genre, mood, uses the sample lore). Folders sort in page order.
STORIES = [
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


def save_story(folder, title, premise, genre, mood, lore_names, story, generated, out=DOCS / "stories"):
    """Write one story in the gallery's format, with its pictures as WebP."""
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
              "generated": generated, "models": models(), "pre_generated": True, "chapters": chapters}
    (target / "story.json").write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n")
    return record


def write_story(premise, genre, mood, lore):
    story = main.new_story()
    for n in range(CHAPTERS):
        prompt = premise if n == 0 else story["choices"][0]
        *_, last = main.write_chapter(prompt, genre, mood, ART_STYLE, story, lore, lore is not None, LENGTH)
        story = last[0]
        if len(story["chapters"]) != n + 1:
            raise SystemExit(f"chapter {n + 1} failed; see the warning above")
        print(f"  chapter {n + 1}: {len(story['chapters'][-1]['text'].split())} words", flush=True)
    return story


def print_tokens(log):
    totals = {}
    for path in log.path.parent.glob("*.jsonl"):
        for event in map(json.loads, path.read_text().splitlines()):
            if "total_tokens" in event:
                totals[event["model"]] = totals.get(event["model"], 0) + event["total_tokens"]
    print("Groq tokens used:", totals or "none reported", f"(total {sum(totals.values())})")


def import_showcase():
    """The app's existing example story, made on 2026-10-23 with the same models and sample lore."""
    story = json.loads((main.SHOWCASE_DIR / "story.json").read_text())
    for chapter in story["chapters"]:
        if chapter.get("image"):
            chapter["image"] = str(main.SHOWCASE_DIR / chapter["image"])
    premise, genre, mood = main.SAMPLE_PREMISE
    save_story("01-moon-bread", "A song for the moon bread", premise, genre, mood, SAMPLE_LORE_NAMES, story,
               "2026-10-23")


def main_(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", help="folder name without its number, e.g. bell-map")
    parser.add_argument("--force", action="store_true", help="rewrite stories that already exist")
    parser.add_argument("--import-showcase", action="store_true")
    args = parser.parse_args(argv)
    if args.import_showcase:
        import_showcase()
        build()
        return
    todo = [s for s in STORIES if (not args.only or s[0].split("-", 1)[1] == args.only)
            and (args.force or not (DOCS / "stories" / s[0]).exists())]
    if not todo:
        print("Nothing to do: every story exists (use --force to rewrite).")
        return
    log = EventLog(Path(tempfile.mkdtemp()))  # local only, to report tokens; never committed
    main.events = log
    main.start_background_tasks()
    lore = main.load_sample_world()[0]
    today = datetime.now(UTC).date().isoformat()
    for folder, title, premise, genre, mood, uses_lore in todo:
        print(f"{folder}: {title}", flush=True)
        story = write_story(premise, genre, mood, lore if uses_lore else None)
        save_story(folder, title, premise, genre, mood, SAMPLE_LORE_NAMES if uses_lore else [], story, today)
    print_tokens(log)
    build()
    print(f"rebuilt {DOCS / 'index.html'}")


if __name__ == "__main__":
    main_()
