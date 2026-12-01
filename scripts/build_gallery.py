"""Build the static gallery (docs/index.html) for GitHub Pages from the stories in docs/stories/.

The page works with no backend: it is plain HTML and CSS. It never contacts the live app on its
own: no status checks, no prefetching, and a Content-Security-Policy that only allows its own
files (plus GoatCounter, if a site code is set). The live app is reached only when someone clicks
"Try live generation". Results come straight from eval/results/, so they can't drift from the evals.

Settings live in docs/site.json: {"live_url": "...", "goatcounter": ""}. Run from the project root:
    python -m scripts.build_gallery
"""
import html
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
REPO = "https://github.com/RohanBabbar/mood-story-rag"
CI_BADGE = f"{REPO}/actions/workflows/ci.yml/badge.svg"
CI_RUNS = f"{REPO}/actions/workflows/ci.yml"
EVAL = ROOT / "eval" / "results"


def percent(value):
    return f"{value * 100:.0f}%"


def results(eval_dir=EVAL):
    """The verified numbers, read from the evaluation outputs."""
    rows = json.loads((eval_dir / "rag_eval.json").read_text())
    app = next(r for r in rows if r.get("is_app_setting"))
    random = next(r for r in rows if r["embedder"].startswith("Random"))
    bm25 = next(r for r in rows if r["embedder"].startswith("BM25"))
    story = (eval_dir / "story_eval.md").read_text()
    copied = re.search(r"\| Ch\. 2 phrases copied from ch\. 1[^|]*\| ([\d.]+%) \| ([\d.]+%) \|", story)
    model = re.search(r"same seed per premise, ([\w.\-]+)", story)
    return {
        "app@4": percent(app["recall@4"]), "app@1": percent(app["recall@1"]),
        "random@4": percent(random["recall@4"]), "random@1": percent(random["recall@1"]),
        "bm25@4": percent(bm25["recall@4"]), "bm25@1": percent(bm25["recall@1"]),
        "bm25_wins@4": bm25["recall@4"] > app["recall@4"],
        "questions": 30, "copied_before": copied.group(1), "copied_after": copied.group(2),
        "story_model": model.group(1),
    }


def load_stories(stories_dir):
    stories = []
    for path in sorted(stories_dir.glob("*/story.json")):
        story = json.loads(path.read_text())
        story["folder"] = path.parent.name
        stories.append(story)
    return stories


def goatcounter(code):
    """GoatCounter's cookie-free counter, or a commented placeholder until a site code is set."""
    if not code:
        return ('<!-- GoatCounter (cookie-free page counts): set "goatcounter" in docs/site.json to your site code\n'
                '     and rebuild. It adds:\n'
                '     <script data-goatcounter="https://YOURCODE.goatcounter.com/count" async\n'
                '             src="https://gc.zgo.at/count.js"></script> -->')
    if not re.fullmatch(r"[a-z0-9-]{1,63}", code):
        raise ValueError("goatcounter must be a GoatCounter site code like 'mysite'")
    return (f'<script data-goatcounter="https://{code}.goatcounter.com/count" async '
            'src="https://gc.zgo.at/count.js"></script>')


def content_policy(code):
    none = "'none'"
    counter = f"https://{code}.goatcounter.com" if code else ""
    return "; ".join([
        "default-src 'self'",  # covers prefetch too: nothing outside this site is fetched in advance
        f"script-src {'https://gc.zgo.at' if code else none}",
        f"connect-src {counter or none}",
        # GitHub serves the CI badge; GoatCounter may count with an image request.
        f"img-src 'self' https://github.com{' ' + counter if code else ''}",
        "style-src 'self'", "media-src 'self'", "base-uri 'none'", "form-action 'none'",
    ])


REQUESTED_NOTE = "requested model; response ID not recorded"
# Shown on a chapter only when its source differs from the rest of its story.
SOURCE_NOTES = {"requested": REQUESTED_NOTE, "response": "ID from the provider's response"}


def chapter_models(story, n):
    """'story X, analysis Y' for chapter n from the story's usage log, or "" if it has none.

    The story's own source is noted once, on its summary line; a model gets a note here only when
    its source differs from the story's (an entry with no source follows the story).
    """
    log = {c["chapter"]: c for c in story.get("usage_log") or []}.get(n)
    if not log:
        return ""
    parts = []
    for role in ("story", "analysis"):
        model = log.get(f"{role}_model")
        if not model:
            parts.append(f"{role}: not recorded")
            continue
        source = log.get(f"{role}_model_source") or story.get("model_source")
        differs = source in SOURCE_NOTES and source != story.get("model_source")
        parts.append(f"{role} {model}" + (f" ({SOURCE_NOTES[source]})" if differs else ""))
    return ", ".join(parts)


def render_story(story, first=False):
    e = html.escape
    models = story["models"]
    lore = ", ".join(story["lore"]) if story["lore"] else "none"
    chapters = []
    for n, chapter in enumerate(story["chapters"], 1):
        picture = ""
        if chapter.get("image"):
            picture = (f'<img src="stories/{e(story["folder"])}/{e(chapter["image"])}" alt="{e(chapter["alt"])}" '
                       'loading="lazy" decoding="async" width="768" height="512">')
        direction = f'<p class="direction">{e(chapter["direction"])}</p>' if chapter.get("direction") else ""
        written_by = chapter_models(story, n)
        written_by = f'<p class="label">{e(written_by)}</p>' if written_by else ""
        paragraphs = "".join(f"<p>{e(p)}</p>" for p in chapter["text"].split("\n") if p.strip())
        chapters.append(f'<section class="chapter"><h4>Chapter {n}</h4>{written_by}{direction}{picture}'
                        f'{paragraphs}</section>')
    requested = f" (story and analysis: {REQUESTED_NOTE})" if story.get("model_source") == "requested" else ""
    return (
        f'<article class="story" id="{e(story["folder"])}">'
        f'<details{" open" if first else ""}><summary><h3>{e(story["title"])}</h3>'
        f'<p class="premise">{e(story["premise"])}</p>'
        f'<p class="label">Pre-generated {e(story["generated"])} · {e(story["genre"])}, {e(story["mood"])} · '
        f'story {e(models["story"])}, analysis {e(models["analysis"])}{e(requested)}, pictures {e(models["pictures"])} · '
        f'lore: {e(lore)}</p></summary>'
        f'{"".join(chapters)}</details></article>'
    )


def render_page(stories, site, numbers):
    e = html.escape
    live = e(site["live_url"].rstrip("/") + "/?ref=gallery")
    code = site.get("goatcounter", "")
    gallery = "".join(render_story(s, first=i == 0) for i, s in enumerate(stories)) or '<p class="empty">Stories are on their way.</p>'
    bm25_note = ("Plain keyword search (BM25) finds the answer in the top 4 slightly more often than this app's "
                 "semantic search. With 30 questions that gap is within noise; the semantic search's clear gain "
                 "is on the first result." if numbers["bm25_wins@4"] else "")
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="{e(content_policy(code))}">
<meta name="referrer" content="strict-origin-when-cross-origin">
<title>Mood Story RAG: example stories</title>
<meta name="description" content="Illustrated stories written by Mood Story RAG, pre-generated so they work any time.">
<link rel="stylesheet" href="style.css">
{goatcounter(code)}
</head>
<body>
<p class="banner" role="note">Live generation may be offline when free credit runs out. The stories below were
pre-generated by the app, so they always work.</p>
<header>
  <h1>Mood Story RAG</h1>
  <p class="lede">Illustrated, multi-chapter stories that pull passages from your own lore files into every chapter.</p>
  <p class="actions">
    <a class="button" href="{live}" rel="noopener">Try live generation</a>
    <a href="{REPO}">Source on GitHub</a>
    <a href="{CI_RUNS}"><img src="{CI_BADGE}" alt="CI status: lint and tests" width="90" height="20"
       loading="lazy"></a>
  </p>
</header>
<main>
<section aria-labelledby="demo-title">
  <h2 id="demo-title">The app in action</h2>
  <video class="demo" autoplay muted loop playsinline preload="metadata" poster="media/demo-poster.webp"
         aria-label="Writing a chapter in the sample world, with its illustration">
    <source src="media/demo.webm" type="video/webm">
    <source src="media/demo.mp4" type="video/mp4">
    <img src="demo.gif" alt="Writing a chapter in the sample world, with its illustration" loading="lazy">
  </video>
</section>

<section aria-labelledby="results-title">
  <h2 id="results-title">Results</h2>
  <div class="table"><table>
    <thead><tr><th>Measure</th><th>Baselines</th><th>This app</th></tr></thead>
    <tbody>
      <tr><td>Answer passage in the top 4, {numbers["questions"]} lore questions</td>
          <td>Random {numbers["random@4"]} · BM25 keyword search <strong>{numbers["bm25@4"]}</strong></td>
          <td>{numbers["app@4"]} (MiniLM + FAISS)</td></tr>
      <tr><td>Answer passage ranked first</td>
          <td>Random {numbers["random@1"]} · BM25 keyword search {numbers["bm25@1"]}</td>
          <td><strong>{numbers["app@1"]}</strong> (MiniLM + FAISS)</td></tr>
      <tr><td>Chapter 2 phrases copied from chapter 1</td>
          <td>Old prompt {numbers["copied_before"]}</td>
          <td><strong>{numbers["copied_after"]}</strong> (new prompt)</td></tr>
    </tbody>
  </table></div>
  <p class="note">{bm25_note} The prompt comparison was measured on {e(numbers["story_model"])}, not on the live
  app's model. Sources: <a href="{REPO}/blob/main/eval/results/rag_eval.md">retrieval</a>,
  <a href="{REPO}/blob/main/eval/results/story_eval.md">prompts</a>.</p>
</section>

<section aria-labelledby="stories-title">
  <h2 id="stories-title">Example stories</h2>
  {gallery}
</section>
</main>
<footer><p>Stories and pictures are AI-generated and unreviewed. Made by Rohan Babbar.</p></footer>
</body>
</html>
"""


def build(docs=DOCS, eval_dir=EVAL):
    site = json.loads((docs / "site.json").read_text())
    page = render_page(load_stories(docs / "stories"), site, results(eval_dir))
    (docs / "index.html").write_text(page)
    return page


if __name__ == "__main__":
    build()
    print(f"wrote {DOCS / 'index.html'}")
