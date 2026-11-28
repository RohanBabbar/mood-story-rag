"""Pause idle tabs so they stop keeping the server awake.

An open Gradio page holds a heartbeat connection to the server for as long as it is open, and on
Modal an open connection keeps the container running (and billing). After a stretch with no
interaction, or a shorter one while the tab is hidden, the page navigates to /paused: a plain page
that loads no Gradio code, so the browser closes the heartbeat. Resuming loads the app again.
"""
import html

PAUSED_PATH = "/paused"
BUSY_MARKER = "data-busy"  # set on the story while a chapter is being written or illustrated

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
</style>
</head>
<body>
<main>
  <h1>Paused to save free credit</h1>
  <p>This demo runs on a free monthly allowance, so idle tabs are paused.</p>
  <a class="resume" href="/">Click to resume</a>
  <p class="note">Resuming starts a fresh page: a story in progress isn't kept, so use Export first next time
  if you want to keep one.</p>
</main>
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
    if (idle || hidden) location.replace("{paused}");  // a real navigation closes the heartbeat
  }}, {check_ms});
}})();
</script>"""
