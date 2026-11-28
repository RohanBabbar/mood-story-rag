"""The idle guard: the paused page, the script's settings, and the marker that blocks pausing mid-chapter."""
from fastapi.testclient import TestClient

from app import main
from app.idle import BUSY_MARKER, PAUSED_PATH, guard_script


def test_the_paused_page_is_plain_html_with_a_resume_link():
    response = TestClient(main.create_server()).get(PAUSED_PATH)
    assert response.status_code == 200 and response.headers["content-type"].startswith("text/html")
    assert "Paused to save free credit" in response.text and 'href="/"' in response.text
    # No Gradio code on the page, so nothing can reopen the heartbeat connection.
    assert "<script" not in response.text and "gradio" not in response.text.lower()


def test_the_app_still_serves_gradio_at_the_root():
    client = TestClient(main.create_server())
    assert client.get("/").status_code == 200
    assert "Paused to save free credit" not in client.get("/").text


def test_the_script_uses_the_configured_timeouts():
    script = guard_script(idle_minutes=10, hidden_minutes=3)
    assert "IDLE_MS = 600000, HIDDEN_MS = 180000" in script
    assert f'location.replace("{PAUSED_PATH}")' in script
    assert "}, 15000);" in script  # checks every 15 s at most


def test_short_timeouts_are_checked_often_enough():
    assert "}, 1500);" in guard_script(idle_minutes=0.1, hidden_minutes=0)


def test_zero_turns_the_guard_off():
    assert guard_script(0, 0) == ""


def test_the_guard_is_in_the_page_head():
    assert "IDLE_MS = " in main.SERVER_OPTIONS["head"]


def test_the_story_is_marked_busy_only_while_it_is_being_written():
    chapter = {"prompt": "", "genre": "Fantasy", "mood": "Eerie", "style": "Watercolor", "text": "Once.",
               "image": None, "lore_used": False}
    for phase in ("writing", "illustrating", "thinking"):
        assert BUSY_MARKER in main.render_story([chapter], phase)
    assert BUSY_MARKER not in main.render_story([chapter])
