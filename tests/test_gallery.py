"""The static gallery: verified numbers only, no unprompted contact with the live app, labelled stories."""
import json
import re

import pytest
from PIL import Image

from scripts import build_gallery, make_gallery

LIVE = "https://rohanbabbar913--mood-story-web.us-east.modal.run"


@pytest.fixture
def docs(tmp_path):
    (tmp_path / "stories").mkdir()
    (tmp_path / "site.json").write_text(json.dumps({"live_url": LIVE, "goatcounter": ""}))
    return tmp_path


def page(docs):
    return build_gallery.build(docs)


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
