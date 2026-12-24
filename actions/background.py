"""Work that doesn't need your screen, so you can keep using the computer meanwhile.

    read_doc / write_doc / create_doc   Google Docs through the Docs API (gdocs.py): the doc
                                        doesn't need to be open, and the screen, mouse and
                                        clipboard are left alone.
    background_task                     a web job done in a hidden Chrome window of VIRA's
                                        own (same look-and-click loop as computer_task). It
                                        returns at once; VIRA says the result when it's done.
    background_status / stop_background_task
    background_browser_login            shows that hidden browser once so you can sign in to
                                        sites (it keeps its own cookies in data/background_browser).

Tasks run one at a time, in the order asked; a second one waits its turn.
"""

from __future__ import annotations

import io
import logging
import queue
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from actions import action

log = logging.getLogger("vira.background")

PROFILE = Path(__file__).resolve().parent.parent / "data" / "background_browser"
VIEW_W, VIEW_H = 1280, 900
MAX_STEPS = 30
MAX_SECONDS = 300.0


# --- Google Docs --------------------------------------------------------------------
@action("read_doc")
def read_doc(doc: str) -> str:
    """The text of a Google Doc (by name, link, or the window title), without opening it."""
    import gdocs

    title, text = gdocs.read(doc)
    if len(text) > 30000:
        text = text[:30000] + "\n[...cut: the doc is longer]"
    return f"Google Doc {title!r}:\n{text.strip() or '(empty)'}"


@action("write_doc")
def write_doc(doc: str, text: str, mode: str = "replace") -> str:
    """Replace a Google Doc's whole text (mode replace) or add to its end (mode append), off screen."""
    import gdocs

    mode = "append" if str(mode).strip().lower() in ("append", "add", "end") else "replace"
    title = gdocs.write(doc, text, mode)
    return f"{'added to' if mode == 'append' else 'rewrote'} the Google Doc {title!r} ({len(text)} characters)"


@action("create_doc")
def create_doc(title: str, text: str = "") -> str:
    """Make a new Google Doc in the user's Drive, optionally with text in it."""
    import gdocs

    name, link = gdocs.create(title, text)
    return f"created the Google Doc {name!r}: {link}"


# --- the hidden browser ---------------------------------------------------------------
@dataclass
class _Job:
    goal: str
    start_url: str = ""
    step: int = 0
    note: str = "waiting"
    started: float = field(default_factory=time.monotonic)


_jobs: queue.Queue[_Job] = queue.Queue()
_waiting: list[_Job] = []
_current: list[_Job] = []
_abort = threading.Event()
_profile_lock = threading.Lock()  # one browser on the profile at a time (a task or the sign-in window)
_worker_started = False
_worker_lock = threading.Lock()


@action("background_task")
def background_task(goal: str, start_url: str = "") -> str:
    """Start a web job in VIRA's hidden browser and return at once; the result is announced later."""
    global _worker_started
    goal = str(goal or "").strip()
    if not goal:
        raise ValueError("no goal given")
    job = _Job(goal, str(start_url or "").strip())
    with _worker_lock:
        ahead = len(_waiting) + len(_current)
        _waiting.append(job)
        _jobs.put(job)
        if not _worker_started:
            threading.Thread(target=_worker, name="background-tasks", daemon=True).start()
            _worker_started = True
    log.info("Background task queued: %r", goal)
    if ahead:
        return f"queued in the background ({ahead} task(s) ahead of it); I'll say when it's done"
    return "started in the background; the user can keep working and I'll say the result when it's done"


@action("background_status")
def background_status() -> str:
    """What the background tasks are doing."""
    with _worker_lock:
        cur, waiting = list(_current), list(_waiting)
    if not cur and not waiting:
        return "no background tasks are running"
    parts = [f"working on {j.goal!r}: step {j.step}, {j.note} ({time.monotonic() - j.started:.0f}s so far)" for j in cur]
    parts += [f"waiting: {j.goal!r}" for j in waiting]
    return "; ".join(parts)


@action("stop_background_task")
def stop_background_task() -> str:
    """Stop the running background task and drop the waiting ones."""
    with _worker_lock:
        dropped = len(_waiting)
        _waiting.clear()
        running = bool(_current)
    while True:
        try:
            _jobs.get_nowait()
        except queue.Empty:
            break
    if running:
        _abort.set()
    if not running and not dropped:
        return "no background task was running"
    return "stopping the background task" + (f" and dropped {dropped} waiting" if dropped else "")


@action("background_browser_login")
def background_browser_login(url: str = "https://accounts.google.com") -> str:
    """Show VIRA's background browser so the user can sign in to a site; close it when done."""
    url = str(url or "").strip() or "https://accounts.google.com"

    def run() -> None:
        with _profile_lock:
            try:
                from playwright.sync_api import sync_playwright

                with sync_playwright() as p:
                    ctx = _launch(p, headless=False)
                    page = ctx.pages[0] if ctx.pages else ctx.new_page()
                    page.goto(url if "://" in url else "https://" + url)
                    closed = threading.Event()
                    ctx.on("close", lambda *_: closed.set())
                    while not closed.wait(0.5):
                        if all(pg.is_closed() for pg in ctx.pages):
                            break
                    try:
                        ctx.close()
                    except Exception:
                        pass
            except Exception:
                log.exception("Background browser sign-in window failed.")

    threading.Thread(target=run, name="background-login", daemon=True).start()
    return ("opened your background browser; the user signs in there and closes the window when done. "
            "Background tasks then use that sign-in")


def _launch(p, headless: bool):
    from actions.builtin import _find_chrome

    PROFILE.mkdir(parents=True, exist_ok=True)
    kw: dict = dict(
        user_data_dir=str(PROFILE),
        headless=headless,
        viewport={"width": VIEW_W, "height": VIEW_H},
        args=["--disable-blink-features=AutomationControlled"],
        ignore_default_args=["--enable-automation"],
    )
    if _find_chrome():  # real Chrome: sites (Google sign-in) treat it like a normal browser
        kw["channel"] = "chrome"
    return p.chromium.launch_persistent_context(**kw)


def _worker() -> None:
    while True:
        job = _jobs.get()
        with _worker_lock:
            if job not in _waiting:
                continue  # dropped by stop_background_task
            _waiting.remove(job)
            _current.append(job)
            _abort.clear()  # inside the lock, so a stop asked for from here on is kept
        job.started = time.monotonic()
        try:
            with _profile_lock:
                result = _run(job)
        except Exception as e:
            log.exception("Background task failed: %r", job.goal)
            result = f"could not finish: {e}"
        finally:
            with _worker_lock:
                _current.clear()
        log.info("Background task %r: %s", job.goal, result)
        _report(job, result)


def _report(job: _Job, result: str) -> None:
    """Remember the result for follow-up questions, and say it once you're free."""
    try:
        import conversation

        if conversation._brain is not None:
            conversation._brain.remember(f"(background task finished: {job.goal})", result)
    except Exception:
        log.exception("Could not add the background result to the conversation.")
    try:
        import memory

        memory.log_exchange(f"(background task: {job.goal})", result, [], [])
    except Exception:
        pass
    import scheduler

    scheduler.announce(f"Sir, the background task is done: {_speakable(result)}", "Background task")


def _speakable(text: str) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= 400 else text[:400].rsplit(" ", 1)[0] + "..."


_KEYS = {
    "ctrl": "Control", "control": "Control", "alt": "Alt", "shift": "Shift", "win": "Meta", "cmd": "Meta",
    "enter": "Enter", "return": "Enter", "esc": "Escape", "escape": "Escape", "tab": "Tab",
    "backspace": "Backspace", "delete": "Delete", "del": "Delete", "space": "Space",
    "pagedown": "PageDown", "pageup": "PageUp", "home": "Home", "end": "End",
    "up": "ArrowUp", "down": "ArrowDown", "left": "ArrowLeft", "right": "ArrowRight",
}


def _key(combo: str) -> str:
    """'ctrl+l' -> 'Control+l' for Playwright."""
    parts = [p.strip() for p in (combo or "enter").replace(" ", "").split("+") if p.strip()]
    return "+".join(_KEYS.get(p.lower(), p.upper() if len(p) > 1 and p[0].lower() == "f" and p[1:].isdigit() else p)
                    for p in parts) or "Enter"


def _shot(page):
    from PIL import Image

    from actions.computer import THUMB_H, THUMB_W, Shot

    jpeg = page.screenshot(type="jpeg", quality=80)
    img = Image.open(io.BytesIO(jpeg))
    thumb = img.convert("L").resize((THUMB_W, THUMB_H)).tobytes()
    return Shot(jpeg, (0, 0, VIEW_W, VIEW_H), "page", img.size, thumb)


def _run(job: _Job) -> str:
    from playwright.sync_api import sync_playwright

    from actions import computer as c

    prompt_head = c._AGENT_PROMPT.replace(
        "You are operating a Windows computer",
        "You are operating a web browser that runs hidden in the background (the user is busy with "
        "other things and can't see it). open_app and switch_tab are not available: use open_url. If a site needs a "
        "login that isn't there, use ask_user to say the user should run background_browser_login",
    )
    run = c.AgentRun(job.goal, background=True)
    with sync_playwright() as p:
        ctx = _launch(p, headless=True)
        try:
            page = ctx.pages[0] if ctx.pages else ctx.new_page()
            if job.start_url:
                page.goto(job.start_url if "://" in job.start_url else "https://" + job.start_url,
                          wait_until="domcontentloaded", timeout=30000)
            for step in range(1, MAX_STEPS + 1):
                job.step = step
                if _abort.is_set():
                    return run.stopped("stopped by the user", step - 1)
                if time.monotonic() - job.started > MAX_SECONDS:
                    return run.stopped("ran out of time", step - 1)
                page = ctx.pages[-1] if ctx.pages else ctx.new_page()  # follow new tabs
                try:
                    page.wait_for_load_state("domcontentloaded", timeout=5000)
                except Exception:
                    pass
                shot = _shot(page)
                run.see(shot)
                where = f"the web page {page.url!r}" if page.url and page.url != "about:blank" else "an empty browser tab"
                d = run.decide(step, shot, prompt_head, where)
                if d is None:
                    continue
                job.note = f"{d.get('action') or ''} {d.get('target') or d.get('text') or ''}"[:80]
                move = run.review(step, d, shot)
                if isinstance(move, str):
                    return move
                if move is None:
                    continue
                note = _do(page, move.act, move.pt, move.text, single_line=move.single_line, notches=move.notches)
                run.record(step, move, note)
                time.sleep(0.8 if move.act != "wait" else 1.5)
            return run.stopped("gave up", MAX_STEPS)
        finally:
            try:
                ctx.close()
            except Exception:
                pass


def _do(page, act: str, pt, text: str, single_line: bool = False, notches: int = 3) -> str:
    if act in ("click", "double_click", "right_click"):
        if pt is None:
            return "no position given, skipped"
        page.mouse.click(pt[0], pt[1], click_count=2 if act == "double_click" else 1,
                         button="right" if act == "right_click" else "left")
        return f"at {pt}"
    if act == "type":
        if pt is not None:
            page.mouse.click(pt[0], pt[1])
            time.sleep(0.15)
            if single_line:
                page.keyboard.press("Control+a")
        page.keyboard.type(text, delay=10)
        return "typed"
    if act == "key":
        page.keyboard.press(_key(text))
        return "pressed"
    if act == "scroll":
        if pt is not None:
            page.mouse.move(pt[0], pt[1])
        page.mouse.wheel(0, (-200 if "up" in text.lower() else 200) * notches)
        return f"scrolled {notches} notch{'es' if notches > 1 else ''}"
    if act == "wait":
        time.sleep(1.5)
        return "waited"
    if act == "open_url":
        url = text if "://" in text else "https://" + text
        try:
            page.goto(url, wait_until="domcontentloaded", timeout=30000)
        except Exception as e:
            return f"page load problem: {str(e)[:80]}"
        return "opened"
    if act == "switch_tab":
        return "not available in the hidden browser: use open_url"
    if act == "open_app":
        return "NOT done: there are no apps in the background browser; use open_url"
    return f"unknown action {act!r}"
