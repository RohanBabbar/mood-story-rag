"""Pause idle tabs so they stop keeping the server awake.

An open Gradio page holds a heartbeat connection to the server for as long as it is open, and on
Modal an open connection keeps the container running (and billing). After a stretch with no
interaction, or while the tab is hidden, the page navigates to /paused: a plain page
that loads no Gradio code, so the browser closes the heartbeat. Resuming loads the app again.

Before leaving, the page copies the visible story text into this tab's sessionStorage, and /paused
shows it read-only. It stays in the visitor's browser: nothing is sent to the server. The page's ?ref= tag
is kept the same way, so "resume" returns to the same tagged URL.
"""
import base64
import hashlib
import html

from app.events import REF_PATTERN

PAUSED_PATH = "/paused"
BUSY_MARKER = "data-busy"  # set on the story while a chapter is being written or illustrated
SAVED_STORY_KEY = "mood-story-paused"  # sessionStorage key shared by the guard and the paused page
SAVED_REF_KEY = "mood-story-ref"  # the page's ?ref= tag, so "resume" returns to the same tagged URL

# The paused page's only script: read the saved chapters and show them as plain text. textContent
# (never innerHTML) means saved text can't become markup, and it makes no network requests.
READ_SAVED_STORY = f"""
const saved = JSON.parse(sessionStorage.getItem("{SAVED_STORY_KEY}") || "[]");
if (saved.length) {{
  const box = document.getElementById("story");
  for (const chapter of saved) {{
    const h = document.createElement("h2"); h.textContent = chapter.heading; box.append(h);
    for (const text of chapter.paragraphs) {{
      const p = document.createElement("p"); p.textContent = text; box.append(p);
    }}
  }}
  box.hidden = false;
}}
// The resume link keeps the page's ?ref= tag, only if it has the shape of a log label.
const ref = sessionStorage.getItem("{SAVED_REF_KEY}") || "";
if (/^{REF_PATTERN.pattern}$/.test(ref)) {{
  document.querySelector("a.resume").href = "/?ref=" + ref;
}}
"""
_SCRIPT_HASH = base64.b64encode(hashlib.sha256(READ_SAVED_STORY.encode()).digest()).decode()
# Enforced by the browser: this page may run only the script above and may open no connections at
# all (connect-src 'none'), so even a bug in it could not reopen the heartbeat or send the story anywhere.
PAUSED_PAGE_CSP = (f"default-src 'none'; script-src 'sha256-{_SCRIPT_HASH}'; style-src 'unsafe-inline'; "
                   "connect-src 'none'; img-src 'none'; form-action 'none'; base-uri 'none'; frame-ancestors 'none'")

PAUSED_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>mood story (paused)</title>
<style>
  :root { color-scheme: light dark; --bg: #f6f1e7; --ink: #2b2620; --accent: #8a4b2a; }
  @media (prefers-color-scheme: dark) { :root { --bg: #1d1a16; --ink: #ece4d6; --accent: #e0a37c; } }
  body { margin: 0; min-height: 100vh; display: grid; place-items: center; background: var(--bg);
         color: var(--ink); font: 18px/1.5 Georgia, serif; padding: 16px; box-sizing: border-box; }
  main { max-width: 32rem; text-align: center; }
  a.resume { display: inline-block; margin-top: 1rem; padding: .7rem 1.4rem; border-radius: 999px;
             background: var(--accent); color: var(--bg); text-decoration: none; font-weight: 600; }
  p.note { font-size: .9rem; opacity: .75; }
  #story { margin-top: 2rem; text-align: left; border-top: 1px solid currentColor; padding-top: 1rem; }
  #story h2 { font-size: 1.1rem; margin: 1.5rem 0 .5rem; }
</style>
</head>
<body>
<main>
  <h1>Paused to save free credit</h1>
  <p>This demo runs on a free monthly allowance, so idle tabs are paused.</p>
  <a class="resume" href="/">Click to resume</a>
  <p class="note">Resuming starts a fresh page. Your story so far is below (read-only), kept only in this
  browser tab; copy it if you want to keep it.</p>
  <section id="story" hidden aria-label="Your story so far"></section>
</main>
<script>""" + READ_SAVED_STORY + """</script>
</body>
</html>
"""


def guard_script(idle_minutes, hidden_minutes):
    """The <script> for the app's <head>, or "" when both timeouts are 0 (off)."""
    idle_ms, hidden_ms = int(idle_minutes * 60_000), int(hidden_minutes * 60_000)
    if not idle_ms and not hidden_ms:
        return ""
    # Check often enough to pause close to the deadline, but at most every 15 s.
    check_ms = min(15_000, max(1_000, min(t for t in (idle_ms, hidden_ms) if t) // 4))
    paused = html.escape(PAUSED_PATH)
    return f"""<script>
(() => {{
  const IDLE_MS = {idle_ms}, HIDDEN_MS = {hidden_ms};
  let lastActive = Date.now(), hiddenSince = document.hidden ? Date.now() : null;
  // Busy: our story is being written or illustrated, or any Gradio event is queued or running.
  const busy = () => !!document.querySelector("[{BUSY_MARKER}], .wrap.pending, .wrap.generating");
  // Copy the visible chapters' text into this tab's sessionStorage for the paused page. Text only.
  const saveStory = () => {{
    try {{  // the ?ref= tag, so the paused page's resume link keeps it
      const ref = (new URLSearchParams(location.search).get("ref") || "").trim().toLowerCase();
      sessionStorage.setItem("{SAVED_REF_KEY}", ref);
    }} catch (e) {{}}
    try {{
      const chapters = [...document.querySelectorAll(".book .chapter")].map(c => ({{
        heading: "Chapter " + (c.querySelector(".numeral")?.textContent || "").replace(".", ""),
        paragraphs: [...c.querySelectorAll(".chapter-text p")].map(p => p.textContent.trim()).filter(Boolean),
      }}));
      sessionStorage.setItem("{SAVED_STORY_KEY}", JSON.stringify(chapters));
    }} catch (e) {{}}  // storage may be blocked or full; pausing matters more than saving
  }};
  for (const name of ["pointerdown", "keydown", "wheel", "touchstart"]) {{
    addEventListener(name, () => {{ lastActive = Date.now(); }}, {{ capture: true, passive: true }});
  }}
  document.addEventListener("visibilitychange", () => {{
    hiddenSince = document.hidden ? Date.now() : null;
    if (!document.hidden) lastActive = Date.now();
  }});
  setInterval(() => {{
    const now = Date.now();
    if (busy()) {{  // never pause mid-chapter; the countdown starts again once it finishes
      lastActive = now;
      if (hiddenSince !== null) hiddenSince = now;
      return;
    }}
    const idle = IDLE_MS && now - lastActive > IDLE_MS;
    const hidden = HIDDEN_MS && hiddenSince !== null && now - hiddenSince > HIDDEN_MS;
    if (idle || hidden) {{
      saveStory();
      location.replace("{paused}");  // a real navigation closes the heartbeat
    }}
  }}, {check_ms});
}})();
</script>"""
