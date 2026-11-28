"""Host the app on Modal: a CPU container that runs only while someone is using it.

Text comes from Groq; the CPU draws SD-Turbo pictures and runs the lore embeddings. (A GPU would
draw in about a second, but Modal requires a payment method for GPUs.) The container is billed per
second while it runs and shuts down after 60 idle seconds; nothing is kept warm.

Size is read from environment variables when you deploy, so it can change without code edits:
    IMAGE_PROVIDER=none        text only: SD-Turbo is neither baked into the image nor loaded
    MODAL_CPU, MODAL_MEMORY_MIB      defaults: 2 cores / 4 GiB with pictures, 0.5 core / 1 GiB text only
    MODAL_SCALEDOWN_SECONDS          default 60
At Modal's list prices that is roughly $0.13/hour with pictures and $0.03/hour text only; check
modal.com/pricing for the current rates and your plan's monthly credit.

One-time setup (the secret holds only the Groq key, read from .env so it never appears on screen):
    modal setup
    f=$(mktemp) && grep '^GROQ_API_KEY=' .env > "$f" && modal secret create mood-story --from-dotenv "$f"; rm -f "$f"
Deploy, from the project root:
    modal deploy deploy/modal_app.py
    IMAGE_PROVIDER=none modal deploy deploy/modal_app.py      # text only
"""
import os
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent
HF_CACHE = "/root/hf-cache"
EVENTS_VOLUME = "mood-story-events"
EVENTS_DIR = "/data/events"


def resources(env=os.environ):
    """Container size and idle time for this deploy, from environment variables.

    Memory with pictures has headroom over SD-Turbo's ~2.1 GB peak (measured on a Mac that was
    swapping): running out of memory would kill the container in the middle of a story.
    """
    image_provider = env.get("IMAGE_PROVIDER", "sd-turbo").lower()
    if image_provider not in ("sd-turbo", "none"):
        raise ValueError(f"IMAGE_PROVIDER must be sd-turbo or none on Modal, not {image_provider!r}")
    text_only = image_provider == "none"
    return {
        "image_provider": image_provider,
        "cpu": float(env.get("MODAL_CPU", "0.5" if text_only else "2")),
        "memory": int(env.get("MODAL_MEMORY_MIB", "1024" if text_only else "4096")),
        "scaledown_window": int(env.get("MODAL_SCALEDOWN_SECONDS", "60")),
    }


def container_env(size):
    """Environment baked into the image. IMAGE_PROVIDER must match the size it chose: a 1 GiB
    text-only container that still thought it had pictures would try to load SD-Turbo and run out
    of memory."""
    return {"HF_HOME": HF_CACHE, "IMAGE_PROVIDER": size["image_provider"],
            # 3 chapters per visitor per day, counted in a modal.Dict so restarts don't reset them.
            "CHAPTERS_PER_DAY": "3", "LIMITS_DICT": "mood-story-limits",
            # Anonymous usage events, one file per container, committed after every line.
            "EVENTS_DIR": EVENTS_DIR, "EVENTS_VOLUME": EVENTS_VOLUME}


SIZE = resources()


def download_models():
    """Bake the models into the image, so a cold start loads them from disk instead of the internet."""
    from sentence_transformers import SentenceTransformer

    SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    if os.environ["IMAGE_PROVIDER"] != "none":
        from diffusers import AutoPipelineForText2Image

        AutoPipelineForText2Image.from_pretrained("stabilityai/sd-turbo")


image = (
    modal.Image.debian_slim(python_version="3.12")
    # The same locked versions as everywhere else, including CPU-only PyTorch.
    .pip_install_from_requirements(str(ROOT / "requirements.txt"))
    .env(container_env(SIZE))
    .run_function(download_models)
    # Only the code and data the app needs: never .env or anything else in the working tree. The
    # app finds its data relative to the `app` package, so both go side by side under /root.
    .add_local_dir(ROOT / "app", "/root/app")
    .add_local_dir(ROOT / "data", "/root/data")
)

app = modal.App("mood-story", image=image)


@app.function(
    cpu=SIZE["cpu"],
    memory=SIZE["memory"],
    secrets=[modal.Secret.from_name("mood-story")],
    # Version 2 is what Modal recommends for new Volumes.
    volumes={EVENTS_DIR: modal.Volume.from_name(EVENTS_VOLUME, create_if_missing=True, version=2)},
    # Gradio keeps each visitor's session in memory, so every request must reach the same container.
    max_containers=1,
    min_containers=0,  # nothing kept warm: a warm container would bill around the clock
    scaledown_window=SIZE["scaledown_window"],
    timeout=10 * 60,
)
@modal.concurrent(max_inputs=100)
@modal.asgi_app()
def web():
    import gradio as gr
    from fastapi import FastAPI

    from app.main import SERVER_OPTIONS, create_app, start_background_tasks

    start_background_tasks()
    return gr.mount_gradio_app(FastAPI(), create_app().queue(), path="/", **SERVER_OPTIONS)
