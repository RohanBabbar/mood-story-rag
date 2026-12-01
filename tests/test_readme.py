"""The README's "Demo availability & usage tracking" section matches what the code actually does."""
import re
from pathlib import Path

import pytest

from app import config, events
from deploy import modal_app

README = (Path(__file__).resolve().parent.parent / "README.md").read_text()
CONFIG = Path(config.__file__).read_text()
SECTION = README.split("## Demo availability & usage tracking", 1)[1].split("\n## ", 1)[0]


def default(name):
    """A setting's default as written in app/config.py (the tests run with some settings overridden)."""
    return re.search(rf'os.getenv\("{name}", "([^"]*)"\)', CONFIG).group(1)


def test_the_top_of_the_readme_links_the_section_and_the_gallery():
    intro = README.split("\n## ", 1)[0]
    assert "(#demo-availability--usage-tracking)" in intro and config.GALLERY_URL in intro
    assert config.GALLERY_URL in SECTION


@pytest.mark.parametrize("row, value", [
    ("Per visitor", f"{modal_app.container_env(modal_app.resources({}))['CHAPTERS_PER_DAY']} chapters"),
    ("Everyone together", f"{default("GLOBAL_CHAPTERS_PER_DAY")} chapters"),
    ("Own Groq key", f"{default("BYO_CHAPTERS_PER_DAY")} chapters per visitor"),
    ("Limit store unreachable", f"{default("FALLBACK_CHAPTERS_PER_DAY")} chapters per container"),
])
def test_the_limits_table_matches_the_live_settings(row, value):
    assert re.search(rf"^\| {row} \| {value} \|", SECTION, re.MULTILINE)


def test_the_stated_timings_match_the_settings():
    assert float(default("CHAPTER_DEADLINE_SECONDS")) == 5 * 60 and "stopped after 5 minutes" in SECTION
    assert default("IDLE_PAUSE_MINUTES") == default("HIDDEN_PAUSE_MINUTES") == "10" and "idle or hidden for 10 minutes" in SECTION
    assert modal_app.resources({})["scaledown_window"] == 60 and "60 seconds after" in SECTION
    assert default("FILE_RETENTION_HOURS") == "24" and "after 24 hours" in SECTION
    from app.limits import SALT_DAYS_KEPT
    assert f"salts are kept {SALT_DAYS_KEPT} days" in SECTION


def test_the_fallback_models_are_the_configured_ones():
    groq = re.search(r'_TEXT_FALLBACKS = "([^"]+)" if TEXT_PROVIDER == "groq"', CONFIG).group(1).split(",")
    story = re.search(r'"groq": "([^"]+)"', CONFIG).group(1)
    analysis = re.search(r'os.getenv\("ANALYSIS_MODEL", "([^"]+)" if TEXT_PROVIDER == "groq"', CONFIG).group(1)
    for model in [story, analysis, *groq]:
        assert model.split("/")[-1] in SECTION


def test_every_event_type_and_known_ref_is_listed():
    for event in events.EVENT_TYPES:
        assert f"`{event}`" in SECTION
    for ref in default("KNOWN_REFS").split(","):
        assert f"`{ref}`" in SECTION


def test_every_logged_field_is_described():
    # If a field is added to the log, this section has to say what it holds.
    described = {"ts": "time (UTC)", "event": "the event", "visitor": "visitor ID", "model": "model ID",
                 "model_source": "came from Groq's response", "prompt_tokens": "token counts",
                 "completion_tokens": "token counts", "total_tokens": "token counts", "limit": "which limit",
                 "byo": "own key", "ref": "`?ref=` tag"}
    assert set(described) == set(events.FIELDS)
    for phrase in described.values():
        assert phrase in SECTION


def test_it_says_what_is_never_logged():
    assert "**What is not logged:** prompts, stories, uploaded lore, Groq keys and IP addresses." in SECTION


def test_it_never_claims_fine_tuned_weights():
    assert "fine-tun" not in SECTION.lower()
