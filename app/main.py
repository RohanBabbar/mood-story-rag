import html
import json
import logging
import random
import statistics
import threading
import time
import uuid
import zipfile
from collections import deque
from contextlib import closing
from pathlib import Path
from urllib.parse import quote

import gradio as gr

from app.config import (
    ADAPTER_REPO,
    BACKEND,
    BYO_CHAPTERS_PER_DAY,
    CHAPTER_DEADLINE_SECONDS,
    CHAPTERS_PER_DAY,
    EVENTS_DIR,
    EVENTS_VOLUME,
    FALLBACK_CHAPTERS_PER_DAY,
    FILE_RETENTION_HOURS,
    GALLERY_URL,
    GLOBAL_CHAPTERS_PER_DAY,
    HIDDEN_PAUSE_MINUTES,
    IDLE_PAUSE_MINUTES,
    IMAGE_MODEL,
    IMAGE_PROVIDER,
    IMAGES_ENABLED,
    KNOWN_REFS,
    LIMITS_DICT,
    MAX_LORE_FILE_MB,
    MAX_LORE_FILES,
    MAX_LORE_WORDS,
    MAX_PROMPT_CHARS,
    OUTPUT_DIR,
    REQUIRE_LOGIN,
    ROOT_DIR,
    TEXT_MODEL,
    TEXT_PROVIDER,
    TRUSTED_PROXY_HOPS,
)
from app.events import (
    ANALYSIS,
    CHAPTER_FAILED,
    CHAPTER_OK,
    LIMIT_HIT,
    LIMITER_FALLBACK,
    VISIT,
    EventLog,
    ref_label,
    volume_committer,
)
from app.idle import BUSY_MARKER, PAUSED_PAGE, PAUSED_PAGE_CSP, PAUSED_PATH, guard_script
from app.limits import VISITOR, DailyLimits, GuardedLimits, MemoryStore, client_address, modal_store
from app.llm import (
    LENGTHS,
    StoryError,
    analyze_chapter,
    build_messages,
    stream_story,
    trim_to_last_sentence,
)
from app.multimodal import (
    ART_STYLES,
    DEFAULT_ART_STYLE,
    NO_ILLUSTRATIONS,
    first_sentences,
    generate_image,
    generate_narration,
    load_image_pipeline,
    scene_cast,
)
from app.rag_pipeline import build_faiss_index, get_embedder, retrieve_context
from app.safety import check_prompt
from app.utils import SUPPORTED_LORE_TYPES, chunk_text, delete_old_files, load_custom_lore

logger = logging.getLogger(__name__)

GENRES = ["Fantasy", "Sci-Fi", "Mystery", "Adventure", "Romance", "Horror", "Comedy", "Drama", "Fairy Tale", "Noir"]
MOODS = ["Hopeful", "Dark", "Whimsical", "Eerie", "Melancholic", "Tense", "Cozy", "Epic", "Bittersweet", "Playful"]

IDEAS = [
    ("A lighthouse keeper finds a door at the bottom of the sea that wasn't there yesterday.", "Fantasy", "Eerie"),
    ("The last botanist on a generation ship discovers the plants have started to whisper.", "Sci-Fi", "Melancholic"),
    ("A retired detective's cat keeps bringing home clues to a murder nobody has reported.", "Mystery", "Whimsical"),
    ("Two rival bakers are snowed in together the night before the village festival.", "Romance", "Cozy"),
    ("A girl and her cat run a tiny bakery on an island that floats above the clouds.", "Fantasy", "Whimsical"),
    ("Every night at 3:14 a.m., the radio in the abandoned station plays tomorrow's news.", "Horror", "Tense"),
    ("A disgraced cartographer is hired to map a city that rearranges itself every sunrise.", "Adventure", "Epic"),
    ("An old robot who repairs umbrellas falls in love with the rain.", "Sci-Fi", "Bittersweet"),
]

PROMPT_PLACEHOLDER = "A lone knight approaches a cave that hums with forgotten music..."
NEXT_PLACEHOLDER = "What happens next? Leave empty to let the story decide, or pick a suggestion."

EMPTY_STORY = """
<div class="empty">
  <p class="empty-title">Nothing written yet.</p>
  <p>Give it a premise (or grab a random idea), choose a mood, and press <b>Start the story</b>.
  Each chapter gets its own illustration, and you decide where it goes next.</p>
</div>
"""

IMAGE_FAILED = "The illustration couldn't be drawn this time. The story continues!"

NO_LORE_STATUS = "No lore loaded. The story can invent its own world."

FINE_TUNED, BASE_MODEL = "Fine-tuned (LoRA)", "Base model"

# A ready-made world and a finished example story, so a first-time visitor sees what the app does
# without inventing a premise or writing lore. The example is made by scripts/make_showcase.py.
SAMPLE_LORE = sorted((ROOT_DIR / "data" / "sample_lore").glob("*.md"))
SAMPLE_PREMISE = (
    "Lila's moon bread has stopped rising, and the only cure is a song from the caves beneath Mount Ardent.",
    "Fantasy",
    "Whimsical",
)
SHOWCASE_DIR = ROOT_DIR / "data" / "showcase"


def new_story():
    return {"chapters": [], "cast": {}, "summary": "", "choices": []}


# === Rendering ===

class WaitEstimate:
    """How long a step usually takes: the median of its recent durations on this server.

    Starts from timings measured on the live Modal app, then follows whatever hardware the app
    actually runs on (SD-Turbo takes ~30 s on a CPU but ~5 s on an Apple Silicon GPU).
    """

    def __init__(self, default_seconds, keep=10):
        self.default = default_seconds
        self.recent = deque(maxlen=keep)

    def record(self, seconds):
        self.recent.append(seconds)

    def describe(self):
        seconds = statistics.median(self.recent) if self.recent else self.default
        if seconds < 8:
            return "a few seconds"
        if seconds < 90:
            return f"about {max(10, round(seconds / 5) * 5)} seconds"
        return f"about {round(seconds / 60)} minutes"


# Defaults measured on the live app (Groq text, SD-Turbo on 4 Modal CPU cores), October 2026: a
# chapter's text was finished 6-7 s after the click, and a picture took 17-28 s after that.
TEXT_WAIT = WaitEstimate(7)
PICTURE_WAIT = WaitEstimate(25)


def _roman(n):
    numerals = [(10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I")]
    out = ""
    for value, symbol in numerals:
        while n >= value:
            out += symbol
            n -= value
    return out


def render_story(chapters, phase=None):
    """Render chapters as HTML. `phase` marks the last chapter as 'writing', 'illustrating' or
    'thinking' (planning the next choices), and shows how long that usually takes."""
    if not chapters:
        return EMPTY_STORY
    parts = []
    for i, chapter in enumerate(chapters, 1):
        is_last = i == len(chapters)
        if chapter["image"]:
            figure = f'<img class="art" src="/gradio_api/file={quote(chapter["image"])}" alt="Illustration for chapter {i}">'
        elif is_last and phase == "illustrating":
            figure = (f'<div class="art art-pending"><span>Drawing the illustration… usually '
                      f"{PICTURE_WAIT.describe()}.<br>Read on while it paints.</span></div>")
        else:
            figure = ""

        paragraphs = [p.strip() for p in chapter["text"].split("\n") if p.strip()]
        body = "".join(f"<p>{html.escape(p)}</p>" for p in paragraphs)
        status = ""
        if is_last and phase == "writing":
            body = (body or "<p></p>")[:-4] + '<span class="cursor"></span></p>'
            status = f"Writing chapter {_roman(i)}… usually {TEXT_WAIT.describe()}."
        elif is_last and phase == "thinking":
            status = "Planning what could happen next…"
        status = f'<p class="status" role="status">{status}</p>' if status else ""

        meta = [chapter["genre"], chapter["mood"], chapter["style"] if chapter["image"] else "",
                chapter.get("model", "")]
        meta = " · ".join(html.escape(m.lower()) for m in meta if m)
        lore = '<span class="lore-mark" title="Grounded in your uploaded lore">lore</span>' if chapter["lore_used"] else ""
        direction = f'<p class="direction">{html.escape(chapter["prompt"])}</p>' if chapter["prompt"] else ""

        parts.append(
            f'<section class="chapter"><div class="chapter-head"><span class="numeral">{_roman(i)}.</span>'
            f'<span class="meta">{meta}{lore}</span></div>{direction}{figure}{status}<div class="chapter-text">{body}</div></section>'
        )
    # The idle guard (app/idle.py) never pauses the page while this marker is present.
    busy = f" {BUSY_MARKER}" if phase else ""
    return f'<div class="book"{busy}>' + '<div class="fleuron">&#8258;</div>'.join(parts) + "</div>"


def render_notes(story):
    """The running summary and cast list shown under the story."""
    if not story["chapters"] or not (story["summary"] or story["cast"]):
        return ""
    out = '<div class="notes">'
    if story["summary"]:
        out += f'<div class="note"><h4>The story so far</h4><p>{html.escape(story["summary"])}</p></div>'
    if story["cast"]:
        people = "".join(
            f"<li><b>{html.escape(name)}</b> {html.escape(look)}</li>" for name, look in story["cast"].items()
        )
        out += f'<div class="note"><h4>Cast</h4><ul>{people}</ul></div>'
    return out + "</div>"


def story_view(story, phase=None, prompt=None):
    """All UI outputs for a story state. While `phase` is set, the story is still being written."""
    busy = phase is not None
    choices = [] if busy else story["choices"]
    if busy:
        button = gr.update(value="Writing...", interactive=False)
    else:
        button = gr.update(value="Write next chapter" if story["chapters"] else "Start the story", interactive=True)
    choice_buttons = [gr.update(value=c, visible=True) for c in choices]
    choice_buttons += [gr.update(visible=False)] * (3 - len(choices))
    return (
        story,
        render_story(story["chapters"], phase),
        "" if busy else render_notes(story),
        prompt if prompt is not None else gr.update(),
        button,
        gr.update(visible=bool(choices)),
        *choice_buttons,
        gr.update(visible=bool(story["chapters"]) and not busy),
    )


# === Callbacks ===

def process_lore(files):
    """Index uploaded lore files for retrieval. Returns (lore_index, status_markdown)."""
    if not files:
        return None, NO_LORE_STATUS
    chunks, sources, problems = [], [], []
    if len(files) > MAX_LORE_FILES:
        problems.append(f"only the first {MAX_LORE_FILES} files are used")
        files = files[:MAX_LORE_FILES]
    words_left = MAX_LORE_WORDS
    for path in files:
        name = Path(path).name
        if Path(path).stat().st_size > MAX_LORE_FILE_MB * 1024 * 1024:
            problems.append(f"{name}: larger than {MAX_LORE_FILE_MB} MB")
            continue
        if words_left <= 0:
            problems.append(f"{name}: lore word limit reached")
            continue
        try:
            words = load_custom_lore(path).split()
            if len(words) > words_left:
                problems.append(f"{name}: only the first {words_left:,} words are used")
                words = words[:words_left]
            words_left -= len(words)
            file_chunks = chunk_text(" ".join(words))
        except ValueError as e:
            problems.append(str(e))
            continue
        except Exception as e:
            problems.append(f"{name}: could not be read ({e})")
            continue
        chunks.extend(file_chunks)
        sources.append(name)

    if not chunks:
        return None, "Couldn't use that: " + " · ".join(problems)
    lore = build_faiss_index(chunks, sources)
    status = (f"Loaded {len(sources)} file{'s' if len(sources) > 1 else ''}, "
              f"{len(chunks)} passage{'s' if len(chunks) > 1 else ''}. Chapters will stick to it.")
    if problems:
        status += "\n\nSkipped: " + " · ".join(problems)
    return lore, status


events = EventLog(EVENTS_DIR or None, commit=volume_committer(EVENTS_VOLUME) if EVENTS_VOLUME else None)
_limit_store = modal_store(LIMITS_DICT) if LIMITS_DICT else MemoryStore()
limits = GuardedLimits(
    DailyLimits(_limit_store, CHAPTERS_PER_DAY, GLOBAL_CHAPTERS_PER_DAY),
    fallback=DailyLimits(MemoryStore(), CHAPTERS_PER_DAY, FALLBACK_CHAPTERS_PER_DAY),
    on_fallback=lambda: events.write(LIMITER_FALLBACK),
)
# Own-key visitors: their own per-visitor count and no global cap, since the text is on their key.
byo_limits = GuardedLimits(
    DailyLimits(_limit_store, BYO_CHAPTERS_PER_DAY, 0, namespace="byo"),
    fallback=DailyLimits(MemoryStore(), BYO_CHAPTERS_PER_DAY, FALLBACK_CHAPTERS_PER_DAY, namespace="byo"),
    on_fallback=lambda: events.write(LIMITER_FALLBACK, byo=True),
)

_GALLERY_LINK = f'<a href="{html.escape(GALLERY_URL)}" target="_blank" rel="noopener">gallery of finished stories</a>'


def limit_message(reached, per_visitor):
    if reached == VISITOR:
        return (f"You've written today's {per_visitor} chapters. This demo runs on free credit, so that's "
                f"the daily limit: come back tomorrow, or browse the {_GALLERY_LINK}.")
    return f"The demo has used up today's free chapters for everyone. Try again tomorrow, or browse the {_GALLERY_LINK}."


def inference_token(oauth_token, request):
    """Pick whose HF token pays for this chapter, enforcing login where it is required."""
    if REQUIRE_LOGIN:
        if oauth_token is None:
            raise StoryError("Sign in with Hugging Face first (button at the top). "
                             "Stories use your own free Hugging Face inference credits.")
        return oauth_token.token
    return None  # use the server's own HF_TOKEN


def clean_own_key(key):
    """A visitor's own Groq key, checked for shape only. The key itself is never echoed back."""
    key = (key or "").strip()
    if not key or TEXT_PROVIDER != "groq":
        return None
    if not key.startswith("gsk_") or len(key) > 200 or any(c.isspace() for c in key):
        raise StoryError("That doesn't look like a Groq API key (they start with gsk_).")
    return key


def ref_of(request):
    """The page's ?ref= tag as a log label (a known tag or "other"), or None. Gradio passes the
    page URL's query string to every event."""
    params = dict(getattr(request, "query_params", None) or {}) if request is not None else {}
    return ref_label(params.get("ref"), KNOWN_REFS)


def log_visit(request: gr.Request = None):
    """Log that the page was opened, with its ?ref= tag. Never breaks the page."""
    try:
        visitor = None if REQUIRE_LOGIN else limits.visitor(client_address(request, TRUSTED_PROXY_HOPS))
        events.write(VISIT, visitor, ref=ref_of(request))
    except Exception as e:
        logger.warning("Could not log a visit (%s)", type(e).__name__)


def check_limits(request, byo=False):
    """Stop here if a daily limit is reached; otherwise return what to count the chapter against.

    Signed-in visitors pay with their own credits, so they aren't limited. If the shared store
    fails, the container's own in-memory cap applies instead (see GuardedLimits).
    """
    if REQUIRE_LOGIN:
        return None
    guarded = byo_limits if byo else limits
    counter, visitor, reached = guarded.check(client_address(request, TRUSTED_PROXY_HOPS))
    if reached:
        events.write(LIMIT_HIT, visitor, limit=reached, byo=byo, ref=ref_of(request))
        raise StoryError(limit_message(reached, guarded.shared.per_visitor))
    return guarded, counter, visitor


def visitor_of(ticket):
    return ticket[2] if ticket else None


def count_chapter(ticket, usage, byo=False, ref=None):
    if ticket is not None:
        guarded, counter, visitor = ticket
        guarded.record(counter, visitor)
    events.write(CHAPTER_OK, visitor_of(ticket), byo=byo, ref=ref, **usage)


def redact(text, secret):
    """Remove a visitor's key from any text shown or logged, in case an error quotes it."""
    return text.replace(secret, "[your key]") if secret else text


def notice(message, story):
    """Show a problem without failing the event.

    Raising gr.Error would stamp an "Error" badge on every output component, which makes the whole
    page look broken for what is usually an expected situation (not signed in, a refused prompt...).
    """
    gr.Warning(message)
    yield story_view(story)


TOO_SLOW = (f"The chapter took longer than {CHAPTER_DEADLINE_SECONDS / 60:g} minutes and was stopped. "
            "It wasn't counted against your daily chapters; please try again.")


def write_chapter(prompt, genre, mood, art_style, story, lore, use_lore, length, model_choice=FINE_TUNED,
                  own_key="", request: gr.Request = None, oauth_token: gr.OAuthToken | None = None):
    """Stream the next chapter (or the first one), then analyse and illustrate it."""
    prompt = (prompt or "").strip()
    mood = (mood or "").strip()
    original = story or new_story()
    try:
        if not original["chapters"] and not prompt:
            raise StoryError("Give the story a premise first, or try a random idea.")
        if len(prompt) > MAX_PROMPT_CHARS:
            raise StoryError(f"Please keep the premise under {MAX_PROMPT_CHARS} characters.")
        refusal = check_prompt(" ".join([prompt, genre or "", mood]))
        if refusal:
            raise StoryError(refusal)
        token = inference_token(oauth_token, request)
        # Used for this request's Groq calls only: never stored, logged or put in a shared client.
        api_key = clean_own_key(own_key)
        visitor = check_limits(request, byo=bool(api_key))
    except StoryError as e:
        yield from notice(str(e), original)
        return

    # Work on a copy so a failed generation leaves the existing story untouched.
    story = {**original, "chapters": list(original["chapters"]), "cast": dict(original["cast"]), "choices": []}
    previous = [c["text"] for c in story["chapters"]]

    context = ""
    if use_lore and lore is not None:
        query = prompt or previous[-1][-600:]
        context = retrieve_context(query, lore)

    messages = build_messages(prompt, genre, mood, context, previous, length, story["cast"], story["summary"])
    chapter = {"prompt": prompt, "genre": genre, "mood": mood, "style": art_style, "text": "", "image": None,
               "lore_used": bool(context),
               # Which model wrote it, so base and fine-tuned chapters can be compared side by side.
               "model": ("fine-tuned" if model_choice == FINE_TUNED else "base") if ADAPTER_REPO else ""}
    story["chapters"].append(chapter)

    # Show the progress line straight away; the first words can take a moment to arrive.
    yield story_view(story, "writing")
    started = last_render = time.monotonic()
    usage = {}  # the model that answered and its token counts, for the usage log
    try:
        # closing() ends the model request as soon as we stop reading, e.g. at the deadline.
        with closing(stream_story(messages, length, token, use_adapter=model_choice == FINE_TUNED, usage=usage,
                                  api_key=api_key)) as pieces:
            for piece in pieces:
                chapter["text"] += piece
                if CHAPTER_DEADLINE_SECONDS and time.monotonic() - started > CHAPTER_DEADLINE_SECONDS:
                    raise StoryError(TOO_SLOW)
                # Throttle UI updates; re-rendering on every token is wasteful.
                if time.monotonic() - last_render > 0.08:
                    last_render = time.monotonic()
                    yield story_view(story, "writing")
        chapter["text"] = trim_to_last_sentence(chapter["text"])
        if not chapter["text"]:
            raise StoryError("The model returned an empty chapter. Please try again.")
        TEXT_WAIT.record(time.monotonic() - started)
    except Exception as e:
        events.write(CHAPTER_FAILED, visitor_of(visitor), model=usage.get("model"), byo=bool(api_key),
                     ref=ref_of(request))
        message = str(e) if isinstance(e, StoryError) else f"Story generation failed: {e}"
        yield from notice(redact(message, api_key), original)
        return

    # Counted only once the text has arrived: failed or timed-out requests don't use up a visitor's day.
    count_chapter(visitor, usage, byo=bool(api_key), ref=ref_of(request))

    illustrate = IMAGES_ENABLED and art_style != NO_ILLUSTRATIONS
    yield story_view(story, "illustrating" if illustrate else "thinking")
    started = time.monotonic()

    analysis_usage = {}
    try:
        notes = analyze_chapter(chapter["text"], story["summary"], story["cast"], token, usage=analysis_usage,
                                api_key=api_key)
        story.update(summary=notes["summary"], cast=notes["cast"], choices=notes["choices"])
    except Exception as e:
        print(redact(f"[analysis failed] {e}", api_key))
        notes = {"scene": "", "scene_characters": []}
    if analysis_usage:
        events.write(ANALYSIS, visitor_of(visitor), byo=bool(api_key), ref=ref_of(request), **analysis_usage)

    if illustrate:
        scene = notes["scene"] or first_sentences(chapter["text"])
        # Stand-ins cover characters the model wouldn't describe, for this picture only: never a bare name.
        characters = scene_cast(scene, notes["scene_characters"], {**story["cast"], **notes.get("stand_ins", {})})
        try:
            chapter["scene"] = scene  # what the picture shows, in words (alt text for galleries)
            chapter["image"] = generate_image(scene, genre, mood or "evocative", art_style, characters, token)
            PICTURE_WAIT.record(time.monotonic() - started)
        except Exception:
            # The details are for the server log only; they mean nothing to a visitor and can leak internals.
            logger.exception("Illustration failed")
            gr.Warning(IMAGE_FAILED)

    yield story_view(story, prompt=gr.update(value="", placeholder=NEXT_PLACEHOLDER))


def follow_choice(choice, genre, mood, art_style, story, lore, use_lore, length, model_choice=FINE_TUNED,
                  own_key="", request: gr.Request = None, oauth_token: gr.OAuthToken | None = None):
    yield from write_chapter(choice, genre, mood, art_style, story, lore, use_lore, length, model_choice,
                             own_key, request, oauth_token)


def random_idea():
    premise, genre, mood = random.choice(IDEAS)
    return premise, genre, mood


def narrate_latest(story):
    if not story["chapters"]:
        raise gr.Error("There's no story to narrate yet.")
    try:
        return gr.update(value=generate_narration(story["chapters"][-1]["text"]), visible=True)
    except Exception as e:
        print(f"[narration failed] {e}")
        raise gr.Error("The narration service didn't respond. Give it a minute and try again.") from e


def export_story(story):
    """Bundle the story as Markdown plus illustrations in a zip."""
    if not story["chapters"]:
        raise gr.Error("There's no story to export yet.")
    # The random suffix keeps two visitors exporting in the same second from sharing a file.
    stamp = time.strftime("%Y%m%d-%H%M%S")
    zip_path = OUTPUT_DIR / f"mood-story-{stamp}-{uuid.uuid4().hex[:8]}.zip"
    lines = ["# My Mood Story", ""]
    with zipfile.ZipFile(zip_path, "w") as zf:
        for i, chapter in enumerate(story["chapters"], 1):
            lines += [f"## Chapter {_roman(i)}", f"*{chapter['genre']} · {chapter['mood'] or 'any mood'}*", ""]
            if chapter["image"] and Path(chapter["image"]).exists():
                image_name = f"chapter_{i}.jpg"
                zf.write(chapter["image"], f"images/{image_name}")
                lines += [f"![Chapter {i}](images/{image_name})", ""]
            lines += [chapter["text"], ""]
        if story["summary"]:
            lines += ["---", "", "## The story so far", "", story["summary"], ""]
        if story["cast"]:
            lines += ["## Cast", ""] + [f"- **{n}**: {look}" for n, look in story["cast"].items()] + [""]
        zf.writestr("story.md", "\n".join(lines))
    return gr.update(value=str(zip_path), visible=True)


def load_sample_world():
    lore, status = process_lore([str(p) for p in SAMPLE_LORE])
    premise, genre, mood = SAMPLE_PREMISE
    status = "Sample world loaded: Veyra and the desert city of Qasr-Amun. " + status
    return lore, status, True, premise, genre, mood


def load_showcase():
    """Show the example story, with its world loaded so it can be continued."""
    story = json.loads((SHOWCASE_DIR / "story.json").read_text())
    for chapter in story["chapters"]:
        if chapter["image"]:
            chapter["image"] = str(SHOWCASE_DIR / chapter["image"])
    first = story["chapters"][0]
    lore, status, use_lore, *_ = load_sample_world()
    return (*story_view(story, prompt=gr.update(value="", placeholder=NEXT_PLACEHOLDER)),
            lore, status, use_lore, first["genre"], first["mood"], first["style"])


def reset_story():
    return (
        *story_view(new_story(), prompt=gr.update(value="", placeholder=PROMPT_PLACEHOLDER)),
        gr.update(value=None, visible=False),
        gr.update(value=None, visible=False),
    )


# === UI ===

INK, PAPER, ACCENT = "#2a2520", "#f4efe6", "#b4532a"
INK_DARK, PAPER_DARK, ACCENT_DARK = "#e9e2d6", "#1c1a17", "#de7b4f"

THEME = gr.themes.Base(
    font=[gr.themes.GoogleFont("IBM Plex Sans"), "system-ui", "sans-serif"],
    font_mono=[gr.themes.GoogleFont("IBM Plex Mono"), "ui-monospace", "monospace"],
    radius_size=gr.themes.sizes.radius_sm,
).set(
    body_background_fill=PAPER, body_background_fill_dark=PAPER_DARK,
    body_text_color=INK, body_text_color_dark=INK_DARK,
    body_text_color_subdued="#7a6f63", body_text_color_subdued_dark="#9b9184",
    background_fill_primary=PAPER, background_fill_primary_dark=PAPER_DARK,
    background_fill_secondary="#ece5d8", background_fill_secondary_dark="#26231f",
    border_color_primary="#e0d6c5", border_color_primary_dark="#36312b",
    block_background_fill="transparent", block_background_fill_dark="transparent",
    block_border_width="0px", block_shadow="none", block_shadow_dark="none",
    block_padding="0px",
    block_label_background_fill="transparent", block_label_background_fill_dark="transparent",
    block_title_background_fill="transparent", block_title_background_fill_dark="transparent",
    block_title_padding="0 0 6px 0", block_label_padding="0 0 6px 0",
    block_title_text_color="#7a6f63", block_title_text_color_dark="#9b9184",
    input_background_fill="#fbf8f2", input_background_fill_dark="#24211d",
    input_border_color="#dbd0be", input_border_color_dark="#3a352f",
    input_border_color_focus=ACCENT, input_border_color_focus_dark=ACCENT_DARK,
    color_accent=ACCENT, color_accent_soft="#f0dccd", color_accent_soft_dark="#3a2a22",
    button_primary_background_fill=INK, button_primary_background_fill_dark=INK_DARK,
    button_primary_background_fill_hover=ACCENT, button_primary_background_fill_hover_dark=ACCENT_DARK,
    button_primary_text_color=PAPER, button_primary_text_color_dark=PAPER_DARK,
    button_primary_border_color="transparent", button_primary_border_color_dark="transparent",
    button_secondary_background_fill="transparent", button_secondary_background_fill_dark="transparent",
    button_secondary_background_fill_hover="#ece5d8", button_secondary_background_fill_hover_dark="#26231f",
    button_secondary_border_color="#cdbfa9", button_secondary_border_color_dark="#3f3933",
    button_secondary_text_color=INK, button_secondary_text_color_dark=INK_DARK,
    checkbox_background_color_selected=ACCENT, checkbox_background_color_selected_dark=ACCENT_DARK,
    checkbox_border_color_selected=ACCENT, checkbox_border_color_selected_dark=ACCENT_DARK,
    link_text_color=ACCENT, link_text_color_dark=ACCENT_DARK,
)

HEAD = (
    '<link rel="preconnect" href="https://fonts.googleapis.com">'
    '<link href="https://fonts.googleapis.com/css2?family=Newsreader:ital,opsz,wght@0,6..72,400;0,6..72,600;'
    '1,6..72,400&display=swap" rel="stylesheet">'
    + guard_script(IDLE_PAUSE_MINUTES, HIDDEN_PAUSE_MINUTES)
)

CSS = (Path(__file__).parent / "style.css").read_text()


def create_app():
    models = [TEXT_MODEL.split("/")[-1]] + ([IMAGE_MODEL.split("/")[-1]] if IMAGES_ENABLED else [])
    credits = f"{' + '.join(models)}, MiniLM + FAISS for lore"
    # The Llama license asks apps built on it to say so.
    llama_notice = " · Built with Llama" if "llama" in TEXT_MODEL.lower() else ""

    # Uploaded lore files live in Gradio's cache; clear them out on the same schedule as our own files.
    retention = int(FILE_RETENTION_HOURS * 3600)
    with gr.Blocks(title="mood story", delete_cache=(3600, retention), analytics_enabled=False) as demo:
        story_state = gr.State(new_story())
        lore_state = gr.State(None)

        gr.HTML(
            '<header class="masthead"><span class="wordmark">mood story</span>'
            '<span class="tagline">illustrated stories that remember their own world</span></header>'
        )
        if REQUIRE_LOGIN:
            with gr.Row(elem_classes="signin"):
                gr.HTML('<p class="hint">Sign in to write. Stories run on your own free Hugging Face credits.</p>')
                gr.LoginButton(size="sm")

        with gr.Row(equal_height=False, elem_classes="layout"):
            with gr.Column(scale=4, min_width=300, elem_classes="sidebar"):
                prompt_input = gr.Textbox(lines=4, label="Premise", placeholder=PROMPT_PLACEHOLDER,
                                          max_length=MAX_PROMPT_CHARS)
                with gr.Row():
                    genre_input = gr.Dropdown(GENRES, value="Fantasy", label="Genre", allow_custom_value=True, min_width=120)
                    mood_input = gr.Dropdown(MOODS, value="Hopeful", label="Mood", allow_custom_value=True, min_width=120)
                with gr.Row():
                    # Text-only servers have no image model, so the style picker is hidden and fixed.
                    art_style_input = gr.Dropdown(list(ART_STYLES) if IMAGES_ENABLED else [NO_ILLUSTRATIONS],
                                                  value=DEFAULT_ART_STYLE if IMAGES_ENABLED else NO_ILLUSTRATIONS,
                                                  label="Art style", min_width=120, visible=IMAGES_ENABLED)
                    length_input = gr.Dropdown(list(LENGTHS), value="Medium", label="Chapter length", min_width=120)
                model_input = gr.Radio([FINE_TUNED, BASE_MODEL], value=FINE_TUNED, label="Story model",
                                       info="Your LoRA adapter, or the same model without it",
                                       visible=bool(ADAPTER_REPO))

                write_btn = gr.Button("Start the story", variant="primary")
                with gr.Row():
                    random_btn = gr.Button("Random idea", size="sm", elem_classes="quiet", min_width=80)
                    sample_btn = gr.Button("Try a sample world", size="sm", elem_classes="quiet", min_width=80)
                    showcase_btn = gr.Button("Read an example", size="sm", elem_classes="quiet", min_width=80)

                with gr.Accordion("World lore", open=False, elem_classes="lore"):
                    gr.Markdown("Upload notes about your world (PDF, TXT or MD). The most relevant bits are "
                                "fed to every chapter so names, places and rules stay consistent.",
                                elem_classes="hint")
                    lore_upload = gr.File(show_label=False, file_types=SUPPORTED_LORE_TYPES,
                                          file_count="multiple", height=110)
                    lore_status = gr.Markdown(NO_LORE_STATUS, elem_classes="hint")
                    use_lore = gr.Checkbox(value=True, label="Use lore when writing")

                # Sent with each request and used only for it: the server never stores this value.
                with gr.Accordion("Use your own Groq key", open=False, visible=TEXT_PROVIDER == "groq"):
                    own_key_input = gr.Textbox(
                        type="password", show_label=False, placeholder="gsk_...", max_length=200,
                        info=f"Optional. Your key is used only for your own requests and is never stored or logged. "
                             f"With it you get {BYO_CHAPTERS_PER_DAY} chapters a day. Free keys: console.groq.com/keys",
                    )

            with gr.Column(scale=7, min_width=340, elem_classes="page"):
                story_html = gr.HTML(EMPTY_STORY)
                with gr.Column(visible=False, elem_classes="choices") as choices_box:
                    gr.HTML('<p class="choices-label">What happens next?</p>')
                    choice_buttons = [
                        gr.Button(visible=False, size="sm", elem_classes="choice") for _ in range(3)
                    ]
                notes_html = gr.HTML("")
                with gr.Row(elem_classes="actions", visible=False) as actions_row:
                    narrate_btn = gr.Button("Read it aloud", size="sm", elem_classes="quiet")
                    export_btn = gr.Button("Download (.zip)", size="sm", elem_classes="quiet")
                    clear_btn = gr.Button("New story", size="sm", elem_classes="quiet")
                audio_output = gr.Audio(label="Narration", type="filepath", visible=False, buttons=["download"])
                download_output = gr.File(label="Your story", visible=False)

        gr.HTML(
            f'<footer class="colophon"><p>made by Rohan Babbar · {html.escape(credits)}{llama_notice}</p>'
            "<p>Stories and pictures are AI-generated and can be odd or wrong. Please keep it general-audience.</p>"
            "</footer>"
        )

        settings = [genre_input, mood_input, art_style_input, story_state, lore_state, use_lore, length_input,
                    model_input, own_key_input]
        outputs = [story_state, story_html, notes_html, prompt_input, write_btn, choices_box, *choice_buttons, actions_row]
        # A local GPU can only run one generation at a time; hosted APIs can handle several.
        concurrency = 1 if BACKEND == "local" else 4

        write_btn.click(write_chapter, inputs=[prompt_input, *settings], outputs=outputs,
                        concurrency_limit=concurrency, concurrency_id="write")
        for button in choice_buttons:
            button.click(follow_choice, inputs=[button, *settings], outputs=outputs,
                         concurrency_limit=concurrency, concurrency_id="write")
        random_btn.click(random_idea, outputs=[prompt_input, genre_input, mood_input])
        lore_inputs = [lore_state, lore_status, use_lore]
        sample_btn.click(load_sample_world, outputs=[*lore_inputs, prompt_input, genre_input, mood_input])
        showcase_btn.click(load_showcase, outputs=[*outputs, *lore_inputs, genre_input, mood_input, art_style_input])
        lore_upload.change(process_lore, inputs=lore_upload, outputs=[lore_state, lore_status])
        narrate_btn.click(narrate_latest, inputs=story_state, outputs=audio_output)
        export_btn.click(export_story, inputs=story_state, outputs=download_output)
        clear_btn.click(reset_story, outputs=[*outputs, audio_output, download_output])
        demo.load(log_visit)

    return demo


def _housekeeping():
    while True:
        delete_old_files(OUTPUT_DIR, FILE_RETENTION_HOURS)
        time.sleep(3600)


def configure_logging():
    """Print this app's info lines (like each illustration's scene and prompt) but only warnings
    from libraries, which would otherwise log every HTTP request."""
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("app").setLevel(logging.INFO)


def start_background_tasks():
    # Runs at startup both locally (launch) and on Modal (deploy/modal_app.py).
    configure_logging()
    threading.Thread(target=_housekeeping, daemon=True).start()
    # Load the embedding model now rather than on the first lore upload, and the image model rather
    # than on the first picture (a ~5 GB download on a fresh server).
    threading.Thread(target=get_embedder, daemon=True).start()
    if IMAGES_ENABLED and IMAGE_PROVIDER != "hf":
        threading.Thread(target=load_image_pipeline, daemon=True).start()


# Shared by launch() and by hosts that mount the app into their own web server (deploy/modal_app.py).
SERVER_OPTIONS = {
    "theme": THEME, "css": CSS, "head": HEAD, "footer_links": [],
    "allowed_paths": [str(OUTPUT_DIR), str(SHOWCASE_DIR)], "max_file_size": f"{MAX_LORE_FILE_MB}mb",
}


def create_server():
    """The web server: the Gradio app at /, plus the plain paused page the idle guard sends tabs to.

    Used for local runs and on Modal, so both serve exactly the same routes.
    """
    from fastapi import FastAPI
    from fastapi.responses import HTMLResponse

    server = FastAPI()
    # Declared before Gradio is mounted at /, so this route wins.
    server.add_api_route(PAUSED_PATH, lambda: HTMLResponse(PAUSED_PAGE, headers={"Content-Security-Policy": PAUSED_PAGE_CSP}),
                         methods=["GET"], include_in_schema=False)
    return gr.mount_gradio_app(server, create_app().queue(), path="/", **SERVER_OPTIONS)


def launch():
    import os

    import uvicorn

    start_background_tasks()
    host = os.getenv("GRADIO_SERVER_NAME", "127.0.0.1")
    port = int(os.getenv("GRADIO_SERVER_PORT", "7860"))
    print(f"Running on http://{'localhost' if host == '127.0.0.1' else host}:{port}")
    uvicorn.run(create_server(), host=host, port=port, log_level="warning")


if __name__ == "__main__":
    launch()
