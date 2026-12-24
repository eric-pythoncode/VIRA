"""Names on your screen right now, so VIRA can spell what you say ("Lovelace", not "Love Lace").

When you start talking, a background thread reads the monitors with Windows' built-in OCR
(on this PC, nothing uploaded, no image kept) plus window and browser tab titles. Ordinary
words are dropped; the few dozen most name-like ones go to Gemini with your recording as
spelling hints. 'screen_words: false' in config.yaml turns it off.

A monitor showing a private window (incognito, a password manager) is not read. Anything with
a digit, @ or underscore in it (codes, emails, file names) is never used.

    python screenwords.py    show the hints VIRA would use for the screen as it is now
"""

from __future__ import annotations

import logging
import re
import threading
import time

log = logging.getLogger("vira.screenwords")

MAX_WORDS = 30
MAX_AGE_S = 45.0  # older than this, the screen has probably changed
TABS_EVERY_S = 15.0
COMMON = 4.6  # wordfreq's 0-8 scale: "subject" 5.0, "cloud" 4.5, "claude" 3.8, "lovelace" 2.7
PRIVATE_RE = re.compile(r"incognito|inprivate|private browsing|password|bitwarden|keepass|lastpass|dashlane", re.I)
WORD_RE = re.compile(r"^[A-Za-z][A-Za-z'’-]*[A-Za-z]$")

_lock = threading.Lock()
_reading: threading.Event | None = None  # set when the read in progress is done
_words: list[str] = []
_read_at = 0.0
_tabs: list[str] = []
_tabs_at = 0.0


def rarity(phrase: str) -> float:
    """How common the phrase's least common word is (lower = more name-like)."""
    from wordfreq import zipf_frequency

    return min((zipf_frequency(w, "en") for w in phrase.split()), default=8.0)


def pick(lines: list[tuple[str, float]], limit: int = MAX_WORDS) -> list[str]:
    """The most name-like words and phrases in (text, weight) lines."""
    score: dict[str, float] = {}
    shown: dict[str, str] = {}

    def add(words: list[str], weight: float, capital: bool) -> None:
        while words and rarity(words[-1]) > 5.5:  # "Claude The" -> "Claude"
            words = words[:-1]
        while words and rarity(words[0]) > 5.5:
            words = words[1:]
        if not words or len(words) > 5:
            return
        text = " ".join(words)
        rare = rarity(text)
        if len(text) < 4 or rare > (COMMON if capital else 3.2) or (not capital and rare == 0):
            return
        if rare == 0 and not all(re.search(r"[aeiouy]", w, re.I) for w in words):  # OCR junk
            return
        key = text.lower()
        points = weight + min(3.0, 5.0 - max(rare, 2.0)) + (1.0 if len(words) > 1 else 0.0) + (1.5 if capital else 0.0)
        score[key] = max(score.get(key, 0.0), points) + (0.2 if key in score else 0.0)
        shown.setdefault(key, text)

    for line, weight in lines:
        run: list[str] = []
        for token in [*line.split(), "|"]:
            bare = token.strip("()[]{}\"“”,.:;!?•·*")
            cut_off = token.endswith(("...", "…"))  # "Instagr..." on a narrow tab
            ok = not cut_off and bool(WORD_RE.match(bare)) and not re.search(r"[a-z][A-Z].*[a-z][A-Z]", bare)
            if ok and bare[0].isupper():
                run.append(bare)
                if token[-1] not in ",.:;!?)":
                    continue
                ok = False  # punctuation ends the phrase; the word is already in it
            if run:
                add(run, weight, True)
                run = []
            if ok:
                add([bare], weight - 1.0, False)
    best = sorted(score, key=lambda k: -score[k])
    out: list[str] = []
    for k in best:  # "Lovelace" adds nothing next to "Ada Lovelace"
        half = rarity(k) < 2.5 and any(o != k and o.startswith(k) and " " not in o for o in score)  # "Aceab"
        if not half and not any(f" {k} " in f" {o.lower()} " for o in out):
            out.append(shown[k])
        if len(out) >= limit:
            break
    return out


def _ocr(box: tuple[int, int, int, int]) -> list[str]:
    import asyncio

    from PIL import ImageGrab
    from winrt.windows.graphics.imaging import BitmapPixelFormat, SoftwareBitmap
    from winrt.windows.media.ocr import OcrEngine
    from winrt.windows.storage.streams import DataWriter

    engine = OcrEngine.try_create_from_user_profile_languages()
    if engine is None:
        raise RuntimeError("Windows has no OCR language installed")
    img = ImageGrab.grab(bbox=box, all_screens=True).convert("RGBA")
    writer = DataWriter()
    writer.write_bytes(img.tobytes("raw", "BGRA"))
    bitmap = SoftwareBitmap.create_copy_from_buffer(writer.detach_buffer(), BitmapPixelFormat.BGRA8, *img.size)

    async def read():
        return await engine.recognize_async(bitmap)

    return [line.text for line in asyncio.run(read()).lines]


def _tab_titles() -> list[str]:
    import uiautomation as auto

    from actions import tabs

    with auto.UIAutomationInitializerInThread():
        hwnd = tabs._browser_window()
        return [title for title, _ in tabs._tabs(hwnd)]


def _read() -> list[str]:
    global _tabs, _tabs_at
    import winutil

    windows = [w for w in winutil.list_windows() if w["title"]]
    private = [w for w in windows if PRIVATE_RE.search(w["title"]) or PRIVATE_RE.search(w["app"] or "")]
    hidden = {w["monitor"] for w in private if not w["minimized"]}
    front = next((w["monitor"] for w in windows if w["active"]), 1)
    lines = [(w["title"], 2.0 if w["active"] else 1.0) for w in windows if w not in private]
    for n, box in enumerate(winutil.monitors(), 1):
        if n in hidden:
            continue
        try:
            lines += [(text, 1.5 if n == front else 0.5) for text in _ocr(box)]
        except Exception as e:
            log.warning("Could not read monitor %d: %s", n, str(e)[:150])
    if private:
        _tabs = []
    elif time.monotonic() - _tabs_at > TABS_EVERY_S:
        try:
            _tabs = _tab_titles()
        except Exception as e:  # no browser open
            _tabs = []
            log.debug("No tab titles: %s", e)
        _tabs_at = time.monotonic()
    return pick(lines + [(t, 1.0) for t in _tabs])


def refresh() -> None:
    """Start reading the screen in the background (does nothing if already reading, or turned off)."""
    global _reading
    import config

    settings = config.load_settings()
    if not (settings.screen_words and settings.screen_context):
        with _lock:
            _words.clear()
        return
    with _lock:
        if _reading is not None and not _reading.is_set():
            return
        done = _reading = threading.Event()

    def work() -> None:
        global _words, _read_at
        t0 = time.monotonic()
        try:
            found = _read()
            with _lock:
                _words, _read_at = found, time.monotonic()
            log.info("Read %d names off the screen in %.2fs.", len(found), time.monotonic() - t0)
        except Exception as e:
            log.warning("Could not read the screen for names: %s", str(e)[:200])
        finally:
            done.set()

    threading.Thread(target=work, name="screenwords", daemon=True).start()


def words(wait_s: float = 0.3) -> list[str]:
    """The latest names, waiting briefly if the screen is still being read."""
    reading = _reading
    if reading is not None:
        reading.wait(wait_s)
    with _lock:
        return list(_words) if time.monotonic() - _read_at < MAX_AGE_S else []


if __name__ == "__main__":
    import sys

    import winutil

    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    winutil.make_dpi_aware()
    refresh()
    print("\n".join(words(10)) or "nothing found")
