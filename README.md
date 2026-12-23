# Mood Story RAG

A web app for writers and game masters that writes illustrated, multi-chapter stories and feeds relevant passages from their uploaded lore files into each chapter.

**[Try the live demo](https://rohanbabbar913--mood-story-web.us-east.modal.run)** (no sign-in; the first load can be slow while the server wakes up). It runs on free credit with daily limits; see [Demo availability & usage tracking](#demo-availability--usage-tracking). The [gallery of finished stories](https://rohanbabbar.github.io/mood-story-rag/) works even when the demo is offline.

[![CI](https://github.com/RohanBabbar/mood-story-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/RohanBabbar/mood-story-rag/actions/workflows/ci.yml)

![Writing a chapter in a sample world](docs/demo.gif)

## Results

| Measure | Baseline | This project |
|---|---|---|
| Answer passage ranked first, 30 lore questions | Random 8%, BM25 keyword search 40% | **57%** (MiniLM + FAISS) |
| Answer passage in top 4, sending 22% of the lore | Random 29%, BM25 keyword search 87% | **83%** (MiniLM + FAISS) |
| Chapter 2 phrases copied from chapter 1 | Old prompt 1.3% | **0.1%** |
| Chapters with dialogue | Old prompt 88% | **100%** |
| Requested genre in a classifier's top 3 | Old prompt 50% | **67%** |

Semantic search beats keyword search on the top result, but by the top 4 the two are level: with 30 questions, gaps under about 10 points are noise. The prompt rows use 24 chapters per version on Llama-3.2-3B, not the live demo's model. Sources: [retrieval](eval/results/rag_eval.md), [prompts](eval/results/story_eval.md).

## How to run

```bash
git clone https://github.com/RohanBabbar/mood-story-rag.git && cd mood-story-rag
python3.12 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
GROQ_API_KEY=your_key python run.py   # free key: https://console.groq.com/keys
```

Then open http://localhost:7860.

## Approach

General-purpose LLMs are good storytellers, but they drift: names change, the rules of the world get broken, and the tone wanders. This app keeps a story on track with:

- **Retrieval (RAG):** upload your world's lore (PDF, TXT or Markdown). It is chunked, embedded and indexed with FAISS, and the most relevant passages are fed to every chapter as canon.
- **Story memory:** a running summary and a cast list with fixed character descriptions, reused by both the writer and the illustrator.
- **A structured prompt:** genre, mood and explicit rules ("something must happen", "never reuse phrases from earlier chapters"), measured against the old prompt below.

Each chapter streams in, gets its own illustration, can be narrated aloud, and ends with three suggested directions for the next one.

**New here?** In the app, press **Read an example** for a finished three-chapter story, or **Try a sample world** to write in a ready-made world with its lore loaded.

## Features

- **Episodic stories:** start from a premise, then continue chapter by chapter with your own direction or one of three suggested choices.
- **Lore-grounded generation:** multiple lore files, overlapping chunks, cosine-similarity retrieval with `all-MiniLM-L6-v2` + FAISS. Chapters that used lore are marked.
- **Consistent characters:** each character gets a fixed look (kind, age, hair, clothing, a distinctive feature) that is substituted for their name in every image prompt.
- **Nine art styles,** or no illustrations at all.
- **Live streaming, narration (gTTS) and export** to Markdown + images in a `.zip`.
- **Built for a public demo:** model fallbacks, per-visitor daily limits, input size limits enforced on the server, automatic cleanup of generated files.

## Architecture

```mermaid
graph TD
    User([Premise / direction, genre, mood]) --> UI[Gradio UI]
    Doc([Lore files: PDF / TXT / MD]) --> UI

    UI --> Chunk[Overlapping chunker]
    Chunk --> Embed[MiniLM-L6 embeddings]
    Embed --> FAISS[(FAISS index)]

    UI --> |Query| FAISS
    FAISS --> |Top-4 lore passages| Prompt[Prompt builder]
    UI --> |Recent chapters, summary, cast| Prompt

    Prompt --> LLM[gpt-oss-120b on Groq<br>fallbacks: gpt-oss-20b, Qwen3]
    LLM --> |Streamed chapter| Story[Storybook view]
    Story --> Analysis[gpt-oss-20b: summary, cast,<br>scene, next choices as JSON]
    Analysis --> Img[SD-Turbo on CPU]
    Analysis --> Story
    Story --> TTS[gTTS narration]
```

## Evaluation

Scripts and full results are in [`eval/`](eval/).

**Retrieval** ([`eval/rag_eval.py`](eval/rag_eval.py)): 30 paraphrased questions over two lore files written with deliberately look-alike details (two queens, two guardians, two bakeries), so retrieval has to tell similar passages apart. The app's setting retrieves the answering passage in the top 4 for **83%** of questions while sending 22% of the lore to the model. Random chunks score 29% and BM25 keyword search scores 87% at the same chunking. Overlapping chunks raised recall@4 at every chunk size, though some of those gaps are within noise; `bge-small` was not consistently better than MiniLM at this sample size, so the smaller model stayed.

**Prompt redesign** ([`eval/story_eval.py`](eval/story_eval.py)): old vs new prompt, 12 premises × 2 chapters each, same seeds, Llama-3.2-3B. Scored with simple text statistics and a zero-shot classifier (`bart-large-mnli`), so these are proxies for comparing versions, not absolute quality.

| Metric | Old prompt | New prompt |
|---|---|---|
| Chapter 2 phrases copied from chapter 1 | 1.3% | **0.1%** |
| Chapters with dialogue | 88% | **100%** |
| Requested genre in classifier's top 3 | 50% | **67%** |
| Requested mood in classifier's top 3 | 46% | 42% (within noise) |

**The LoRA adapter** ([`eval/adapter_check.py`](eval/adapter_check.py), [results](eval/results/adapter_check.md)). The original college project fine-tuned Llama-3.2-3B with LoRA. Its weight update is 0.006% of the weights it modifies. With fixed seeds, 6 of 8 openings matched the base model word for word and the other 2 diverged partway through, so the fine-tune has almost no effect. Rather than claim a fine-tune that does nothing useful, the app uses a stronger hosted model; adapter support stays available for the local backend (`ADAPTER_REPO`), with a toggle to compare base and fine-tuned output side by side.

## Design decisions

- **Text on Groq's free tier.** gpt-oss-120b writes chapters at no cost to visitors, so the demo needs no sign-in. The JSON analysis runs on the smaller gpt-oss-20b, which also keeps it off the story model's rate limit; Groq's limits are per model, so a rate-limited model falls back to the next one.
- **Images on the server's own CPU.** The hosted image options need paid credits or a GPU, so SD-Turbo draws each picture in a single step on the CPU, one at a time. The text is shown first and the picture fills in after. Stable Diffusion reads only 77 prompt tokens, so prompts lead with the core art style, then the scene with each character's look.
- **Never switch models mid-chapter.** Fallbacks happen only before any text has streamed, so a chapter never has a seam where the voice changes.
- **Safety in layers.** Unacceptable premises are refused, the writer is told to keep things general-audience, and illustration prompts are written by the model from the chapter, so a visitor's text never goes straight to the image model.

## Limitations and what didn't work

- **Retrieval does not beat keyword search at top 4.** MiniLM + FAISS scores 83% and BM25 87%, which is within noise. Its clear gain is on the first result (57% vs 40%).
- **The evaluation is small.** It uses 30 questions over 1,588 words of lore, and the same files were used to choose the settings, so there is no held-out set.
- **Lore use in the stories is not measured.** The evaluation checks that the right passage is retrieved, not that the chapter stays faithful to it.
- **The prompt results come from a different model.** They were measured on Llama-3.2-3B, and the live demo runs gpt-oss-120b. Requested mood did not improve (46% to 42%, within noise).
- **Pictures are rough.** One SD-Turbo step on a CPU limits quality, and prompts are limited to 77 tokens, so details can be lost or not match the chapter.
- **The LoRA fine-tune didn't work** (see [Evaluation](#evaluation)). Better image models were ruled out because they need paid credits or more GPU than free hosting allows.

## What I'd try next

- Combine BM25 and MiniLM (hybrid search), then compare on a larger question set with held-out lore.
- Retest `bge-small`, which scored 93% vs 83% at the app's chunking on this small set.
- Measure lore faithfulness by comparing chapters written with and without retrieval.
- Re-run the prompt evaluation on gpt-oss-120b.

## Development

Use the commands under [How to run](#how-to-run), or put your key in a `.env` file (`cp .env.example .env`). The first illustration downloads SD-Turbo.

### Tests

```bash
pip install -r requirements-dev.txt
ruff check . && pytest
```

The tests replace every model with a small fake, so they run with no network or API keys. CI runs them on every pull request.

### Dependencies

`requirements*.txt` are lock files with every package pinned, so local runs and the deployed app install exactly the same versions. Edit the matching `requirements*.in` file instead, then regenerate the lock with the command at the top of the `.txt` file (needs `pip install -r requirements-dev.txt`). To upgrade a single package, add `--upgrade-package <name>` to that command.

### Running every model on your own machine

To run Llama-3.2-3B and Stable Diffusion 1.5 locally (a GPU or Apple Silicon is strongly recommended):

```bash
pip install -r requirements-local.txt
MODEL_BACKEND=local python run.py
```

## Deploy

The live demo runs on [Modal](https://modal.com): a 2-core CPU container (0.5 core with `IMAGE_PROVIDER=none`) that starts when someone opens the page and shuts down after 60 idle seconds, so it only spends Modal's free monthly credit while in use. Text comes from Groq; the CPU draws each picture with SD-Turbo while the chapter is already on screen.

```bash
pip install -r requirements-dev.txt
modal setup                                   # log in once
f=$(mktemp) && grep '^GROQ_API_KEY=' .env > "$f" && modal secret create mood-story --from-dotenv "$f"; rm -f "$f"
modal deploy deploy/modal_app.py              # prints the public URL
```

[`deploy/modal_app.py`](deploy/modal_app.py) installs the same locked dependencies and bakes the models into the image so cold starts don't download them.

### Settings

| Variable | Default | Purpose |
|---|---|---|
| `GROQ_API_KEY` | none | Groq key; when set, text runs on Groq and no sign-in is needed |
| `TEXT_PROVIDER` / `IMAGE_PROVIDER` | `groq` / `sd-turbo` | Use `hf` for Hugging Face Inference Providers (needs `HF_TOKEN` and credits) |
| `TEXT_MODEL` / `ANALYSIS_MODEL` | gpt-oss-120b / gpt-oss-20b | Story writer and JSON analysis models |
| `TEXT_FALLBACK_MODELS` | gpt-oss-20b, Qwen3 | Comma-separated backups tried in order |
| `CHAPTERS_PER_DAY` | `3` on Modal | Chapters per visitor per day (`0` = unlimited) |
| `GLOBAL_CHAPTERS_PER_DAY` | `60` | Chapters per day for all visitors together (`0` = unlimited) |
| `IDLE_PAUSE_MINUTES` / `HIDDEN_PAUSE_MINUTES` | `10` / `10` | Pause an idle or hidden tab so it stops keeping the server awake (`0` = off) |
| `BYO_CHAPTERS_PER_DAY` | `10` | Chapters per day for a visitor using their own Groq key (no global cap) |
| `CHAPTER_DEADLINE_SECONDS` | `300` | Stop a chapter whose text takes longer than this in all; not counted against limits (`0` = off) |
| `KNOWN_REFS` | `gallery,resume,linkedin,github` | `?ref=` tags logged as they are; any other value is logged as `other` |
| `FALLBACK_CHAPTERS_PER_DAY` | `10` | Cap for everyone on one container while the limit store is unreachable |
| `TRUSTED_PROXY_HOPS` | `0` | Proxies you control in front of the app; see `app/limits.py` |
| `GALLERY_URL` | GitHub Pages URL | Where the "limit reached" message points |
| `REQUIRE_LOGIN` | on only with `TEXT_PROVIDER=hf` | Visitors sign in so inference uses their own HF credits |
| `FILE_RETENTION_HOURS` | `24` | Generated images, audio and exports older than this are deleted |

### Gallery (GitHub Pages)

`docs/` is a static gallery of pre-generated stories that works even when the live app is offline. It is built from `docs/stories/*/story.json` and the results in `eval/results/` by `python -m scripts.build_gallery`; `python -m scripts.make_gallery` writes new stories (it uses Groq tokens). Settings are in `docs/site.json`: the live app's URL and an optional GoatCounter site code for cookie-free page counts.

Link to it with a `?ref=` tag so page counts show where visitors came from, for example `?ref=resume`, `?ref=linkedin` or `?ref=github`. The gallery's own "Try live generation" button adds `?ref=gallery`.

## Demo availability & usage tracking

The live demo is a portfolio project paid for with free allowances, not a service. Here is what that means for visitors, and exactly what it records.

**What it runs on**

- **Modal's free monthly credit** pays for the server. It runs only while someone has the page open and stops 60 seconds after the last one leaves. A tab left idle or hidden for 10 minutes is sent to a plain "paused" page, so a forgotten tab doesn't keep the server running. If the month's credit runs out, the demo is offline until it renews.
- **Groq's free tier** writes the text. Groq limits each model separately, so when a model is rate-limited or unavailable the call moves to the next one. Stories try gpt-oss-120b, then gpt-oss-20b, then qwen3.8-27b; the analysis tries gpt-oss-20b, then qwen3.8-27b. A chapter may therefore be written by a smaller model than usual; the app logs which model actually answered.
- **The [gallery](https://rohanbabbar.github.io/mood-story-rag/)** is static GitHub Pages with five pre-generated stories, so it stays up when the demo is offline or out of chapters for the day. Each story lists the models and tokens recorded when it was written.

**Daily limits** (reset at midnight UTC)

| Limit | On the live demo | When it's reached |
|---|---|---|
| Per visitor | 3 chapters | The message points to the gallery; an own Groq key still works |
| Everyone together | 60 chapters | Same, for everyone, until the next day |
| Own Groq key | 10 chapters per visitor | Uses the visitor's own Groq allowance, so it isn't part of the shared 60 |
| Limit store unreachable | 10 chapters per container | A fallback cap so an outage can't mean unlimited use |

Only finished chapters count. A chapter that fails, or is stopped after 5 minutes, doesn't use up a visitor's chapters. An own key is used for that visitor's requests only and is never stored or logged.

**What is logged**

One JSON line per event, written to a Modal Volume that only the owner can read. Each line can contain only these fields, and the code refuses anything else:

- the time (UTC) and the event: `visit` (the page was opened), `chapter_ok`, `chapter_failed`, `analysis`, `limit_hit` or `limiter_fallback`
- a visitor ID: an HMAC of the IP address with a random salt that changes every UTC day, so the same person can be counted within a day but not linked across days or back to an address once that day's salt is deleted (salts are kept 7 days)
- the model ID, whether it came from Groq's response or is the one requested, and token counts
- which limit was hit, and whether the visitor used their own key (yes or no)
- the `?ref=` tag, only if it is one of `KNOWN_REFS` (`gallery`, `resume`, `linkedin`, `github` by default); any other value is logged as `other`, so a link can't put a name or email into the log. A tab that resumes from the paused page keeps its tag, and the reload counts as another visit.

**What is not logged:** prompts, stories, uploaded lore, Groq keys and IP addresses. To write a chapter, the prompt and relevant lore passages are sent to Groq, under Groq's own terms; Modal and Groq keep their own request logs, which this app doesn't control. Generated pictures and exports are deleted from the server after 24 hours, and the story shown on the paused page stays in the visitor's own browser tab.

The gallery counts page views with [GoatCounter](https://www.goatcounter.com) (cookie-free) only when a site code is set in `docs/site.json`; it is off by default. `python -m scripts.usage_stats` summarises the app's log per day: chapters, visitors, limits hit, tokens per model, and visits and chapters per `?ref=` tag.

## Licenses and content

- Code: MIT.
- gpt-oss and Qwen3 are Apache 2.0. SD-Turbo is under the [Stability AI Community License](https://stability.ai/license). With `TEXT_PROVIDER=hf` or the local backend, text is **Built with Llama** under the Llama Community License.
- Stories and pictures are AI-generated and unreviewed: the safety layers above reduce problems but are not a full moderation system.

## Repository structure

```
mood-story-rag/
├── run.py                 # Entry point
├── app/
│   ├── main.py            # Gradio UI and event handlers
│   ├── style.css          # Storybook styling
│   ├── config.py          # Env vars, provider + model selection
│   ├── llm.py             # Prompts, streaming generation, fallbacks, chapter analysis
│   ├── rag_pipeline.py    # Embeddings, FAISS index, retrieval
│   ├── multimodal.py      # Illustrations and narration
│   ├── safety.py          # Prompt blocklist
│   └── utils.py           # Lore file parsing and chunking
├── data/
│   ├── sample_lore/       # The sample world, also used by the retrieval evaluation
│   └── showcase/          # The "Read an example" story
├── deploy/modal_app.py    # Modal hosting
├── eval/                  # Retrieval, story-quality and adapter evaluations, with results
├── scripts/               # make_showcase.py
├── tests/                 # Offline test suite (fake models)
└── notebooks/             # Original Kaggle experiments
```

Started as a college project exploring LoRA fine-tuning and RAG for controllable storytelling.
