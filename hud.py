"""A small always-on-top panel showing what VIRA heard, is doing and answered.

While you talk it writes your words as they're recognised. Once you stop, double-click any
word to fix it: VIRA holds off while you type, then acts on the corrected words.
    Enter   use the corrected words      Tab   fix the next word too      Esc   leave as it was

It never takes focus (WS_EX_NOACTIVATE) except while you're fixing a word, stays out of
screenshots (WDA_EXCLUDEFROMCAPTURE) and Alt+Tab (WS_EX_TOOLWINDOW), and hides itself a
few seconds after a conversation ends. VIRA_SCREENSHOTS=1 (in .env) lets screenshots show it.
Buttons:
    Go ahead / Cancel   answer a "shall I?" question without speaking
    Stop                cut VIRA off while it thinks or talks
    Copy                put the shown text (worked steps, code) on the clipboard
    x                   hide the panel

Every function here is thread-safe and a no-op when the panel is off
(config.yaml: hud: false) or tkinter can't start. Tk runs on its own thread.
Everything is drawn on one canvas, so the text sits on the background without boxes around it.

It stays small: a slim strip until there are words, long text cut short, and the close button
and full text only while the mouse is over it. The frosted glass is what's really behind the
panel, blurred and darkened; those pixels are only used for that and never saved or sent.

It moves a little so it feels alive: it fades and slides in and out, glides between sizes, new
words and replies fade in, the state dot pulses, the state colour glides to the next one, the
voice line rises fast and falls slowly, buttons brighten under the mouse. All of it is off if
Windows' "Show animations" setting is off.
"""

from __future__ import annotations

import ctypes
import logging
import math
import os
import queue
import sys
import threading
import time
from collections import deque
from typing import Callable

log = logging.getLogger("vira.hud")

WIDTH = 320
SLIM = 210  # width while there are no words to show
PAD = 14
MARGIN = 12
MAX_LINES = 3  # longer text is cut to this until the mouse is over the panel
OFFSCREEN = -20000  # where the panel waits while hidden
HIDE_AFTER_S = 6.0  # idle this long -> hide
HIDE_AFTER_SHOWN_S = 90.0  # ...unless it's showing worked steps/code you may be reading
EDIT_IDLE_S = 30.0  # a word left half-fixed this long is put back, so VIRA isn't held up forever

TINT = (16, 32, 42)  # the glass colour
GLASS_EVERY_S = 0.4  # how often the glass catches up with what's behind it
WELL, FIELD = "#0b1820", "#f2f6f3"
FG, SOFT = "#f2f6f3", "#d3e0e1"
GO, GO_TEXT, QUIET, WARN = "#7fe0c3", "#08201b", "#2f4c59", "#f7bd5b"
STATE_STYLE = {
    "idle": ("#a9bcc1", ""),  # "" = the assistant's name
    "listening": ("#7fe0c3", "Listening"),
    "thinking": ("#f7bd5b", "Thinking"),
    "speaking": ("#8cc8ff", "Speaking"),
}
BARS = 22
FADE_S = 0.24  # how long a new word or line takes to fade in


def _assistant_name() -> str:
    import config

    return config.assistant_name()


def _rgb(h: str) -> list[float]:
    return [float(int(h[i: i + 2], 16)) for i in (1, 3, 5)]


def _hex(c) -> str:
    return "#%02x%02x%02x" % tuple(max(0, min(255, int(round(v)))) for v in c)


def _mix(a, b, t: float) -> list[float]:
    return [x + (y - x) * t for x, y in zip(a, b)]


def _out(p: float) -> float:
    """Ease out: quick start, soft landing."""
    return 1 - (1 - p) ** 3


def _inout(p: float) -> float:
    """Ease in and out: for leaving."""
    return p * p * (3 - 2 * p)


def _animations_on() -> bool:
    """Windows' 'Show animations' setting (Settings > Accessibility > Visual effects)."""
    try:
        v = ctypes.c_int(1)
        ctypes.windll.user32.SystemParametersInfoW(0x1042, 0, ctypes.byref(v), 0)  # SPI_GETCLIENTAREAANIMATION
        return bool(v.value)
    except Exception:
        return True

_q: queue.Queue = queue.Queue()
_levels: deque[float] = deque([0.0] * BARS, maxlen=BARS)  # mic loudness, newest last
_thread: threading.Thread | None = None
_failed = False
_lock = threading.Lock()
editing = threading.Event()  # set while you're fixing a word: VIRA waits before acting
on_button: Callable[[str], None] | None = None  # set by conversation.py: "approve" / "cancel"
# set by conversation.py: (words as heard, words as corrected, [(wrong, right), ...])
on_fix: Callable[[str, str, list], None] | None = None


def _enabled() -> bool:
    if _failed or sys.platform != "win32":
        return False
    try:
        import config

        return config.load_settings().hud
    except Exception:
        return True


def _post(kind: str, *args) -> None:
    global _thread
    if not _enabled():
        return
    with _lock:
        if _thread is None:
            _thread = threading.Thread(target=_run, name="hud", daemon=True)
            _thread.start()
    _q.put((kind, args))


def start() -> None:
    """Create the panel now (hidden), so its one-time setup happens at launch, not mid-conversation."""
    _post("noop")


def state(name: str) -> None:
    _post("state", name)


def level(rms: float) -> None:
    """How loud the mic is right now, for the moving line. Cheap: called for every audio block."""
    _levels.append(float(rms))


def live(text: str) -> None:
    """Your words so far, while you're still talking. '' = it was only noise: put back what was there."""
    _post("live", text)


def heard(text: str) -> None:
    _post("heard", text)


def reply(text: str, show: str = "") -> None:
    _post("reply", text, show)


def action(text: str) -> None:
    _post("action", text)


def pending(text: str) -> None:
    """A question waiting for yes/no: shows Go ahead / Cancel buttons."""
    _post("pending", text)


def clear_pending() -> None:
    _post("pending", "")


# --- Tk side (runs only on the hud thread) ------------------------------------


def _run() -> None:
    global _failed
    try:
        _Panel().loop()
    except Exception:
        _failed = True
        log.exception("On-screen panel stopped; VIRA carries on without it.")
    finally:
        editing.clear()  # never leave VIRA waiting for a panel that's gone


def _behind(x: int, y: int, w: int, h: int, sw: int, sh: int):
    """The screen under the panel, shrunk to sw x sh (the panel itself is excluded from captures)."""
    from ctypes import wintypes

    from PIL import Image

    u32, gdi = ctypes.WinDLL("user32"), ctypes.WinDLL("gdi32")
    H, I = ctypes.c_void_p, ctypes.c_int
    u32.GetDC.restype = gdi.CreateCompatibleDC.restype = gdi.CreateCompatibleBitmap.restype = H
    gdi.SelectObject.restype = H
    u32.GetDC.argtypes = gdi.CreateCompatibleDC.argtypes = gdi.DeleteDC.argtypes = gdi.DeleteObject.argtypes = [H]
    u32.ReleaseDC.argtypes = gdi.SelectObject.argtypes = [H, H]
    gdi.CreateCompatibleBitmap.argtypes = [H, I, I]
    gdi.SetStretchBltMode.argtypes = [H, I]
    gdi.StretchBlt.argtypes = [H, I, I, I, I, H, I, I, I, I, wintypes.DWORD]
    gdi.GetDIBits.argtypes = [H, H, wintypes.UINT, wintypes.UINT, H, H, wintypes.UINT]
    screen = u32.GetDC(None)
    mem = gdi.CreateCompatibleDC(screen)
    bmp = gdi.CreateCompatibleBitmap(screen, sw, sh)
    old = gdi.SelectObject(mem, bmp)
    try:
        gdi.SetStretchBltMode(mem, 4)  # HALFTONE: averages pixels instead of skipping them
        ok = gdi.StretchBlt(mem, 0, 0, sw, sh, screen, x, y, w, h, 0x00CC0020)  # SRCCOPY
        gdi.SelectObject(mem, old)
        head = (ctypes.c_uint32 * 10)(40, sw, ctypes.c_uint32(-sh).value, 1 | 32 << 16)  # top-down, 32-bit
        buf = ctypes.create_string_buffer(sw * sh * 4)
        if not ok or not gdi.GetDIBits(mem, bmp, 0, sh, buf, head, 0):
            raise OSError("screen copy failed")
    finally:
        gdi.DeleteObject(bmp)
        gdi.DeleteDC(mem)
        u32.ReleaseDC(None, screen)
    return Image.frombuffer("RGB", (sw, sh), buf.raw, "raw", "BGRX", 0, 1)


class _Panel:
    def __init__(self) -> None:
        import tkinter as tk
        import tkinter.font as tkfont

        self.tk = tk
        u32 = ctypes.windll.user32
        # A new process's first window takes the foreground, even withdrawn. Hand it back
        # to whatever you were using once the panel is set up.
        prev = u32.GetForegroundWindow()
        root = self.root = tk.Tk()
        root.withdraw()
        root.overrideredirect(True)
        root.attributes("-topmost", True)
        root.attributes("-alpha", 0.0)
        self.scale = root.winfo_fpixels("1i") / 96.0  # VIRA is DPI-aware: Tk works in real pixels

        have = set(tkfont.families(root))

        def font(px: int, *names: str, weight: str = "normal"):
            family = next((n for n in names if n in have), "Segoe UI")  # Variable is Windows 11 only
            return tkfont.Font(root=root, family=family, size=-self.px(px), weight=weight)

        self.f_state = font(12, "Bahnschrift", "Segoe UI Semibold")
        self.f_words = font(15, "Segoe UI Variable Text", "Segoe UI")
        self.f_reply = font(13, "Segoe UI Variable Text", "Segoe UI")
        self.f_small = font(11, "Segoe UI Variable Small", "Segoe UI")
        self.f_btn = font(12, "Segoe UI Variable Text Semibold", "Segoe UI Semibold")
        self.f_mono = font(12, "Cascadia Mono", "Consolas")

        c = self.c = tk.Canvas(root, highlightthickness=0, borderwidth=0, bg="#%02x%02x%02x" % TINT)
        c.pack(fill="both", expand=True)
        self.show_box = tk.Text(
            c, bg=WELL, fg=FG, font=self.f_mono, wrap="word", relief="flat", padx=self.px(10), pady=self.px(8),
            borderwidth=0, highlightthickness=0,
        )
        self.entry_var = tk.StringVar(root)
        self.entry = tk.Entry(
            c, textvariable=self.entry_var, font=self.f_words, bg=FIELD, fg=GO_TEXT, insertbackground=GO_TEXT,
            selectbackground=GO, selectforeground=GO_TEXT, relief="flat", borderwidth=0, highlightthickness=0,
        )
        # These two are widgets, kept across redraws (a rebuilt entry would lose the cursor).
        self.show_item = c.create_window(0, 0, window=self.show_box, anchor="nw", state="hidden")
        self.entry_item = c.create_window(0, 0, window=self.entry, anchor="nw", state="hidden")
        self.entry_var.trace_add("write", lambda *_: self._typed())
        self.entry.bind("<Return>", lambda _e: self._end_edit(True))
        self.entry.bind("<Escape>", lambda _e: self._end_edit(False))
        self.entry.bind("<Tab>", lambda e: self._next_word(1))
        self.entry.bind("<Shift-Tab>", lambda e: self._next_word(-1))
        c.bind("<Button-1>", self._click)
        c.bind("<Double-Button-1>", self._double_click)
        c.bind("<Motion>", self._hover)
        c.bind("<Leave>", lambda _e: (setattr(self, "mouse", (-1, -1)), self._set_hover(None)))

        # what's shown
        self.state = "idle"
        self.words: list[str] = []
        self.is_live = False  # words still being spoken: they change, so they can't be fixed yet
        self.stale = True  # the words belong to an earlier turn
        self.before_live: tuple | None = None
        self.reply_text = self.act_text = self.ask_text = self.show_text = ""
        self.copied = False
        # fixing words
        self.edit_at: int | None = None
        self.edit_words: list[str] = []
        self.edit_touched = 0.0
        self.focus_back = 0
        self.fixed_before = False  # the hint goes away once you've used it
        # drawing
        self.hits: list[tuple] = []  # (x0, y0, x1, y1, callback)
        self.boxes: list[tuple] = []  # (x0, y0, x1, y1) of each word
        self.hover: int | None = None
        self.bars: list[int] = []
        self.caret = 0
        self.bg_key = self.bg_img = None
        self.glass = True  # False if Windows can't leave the panel out of its own backdrop
        self.glass_at = 0.0
        self.shootable = os.environ.get("VIRA_SCREENSHOTS", "").strip() == "1"  # let screenshots show the panel
        self.inside = False  # the mouse is over the panel
        self.geom: tuple | None = None
        self.peak = 0.02
        # motion
        self.motion = _animations_on()
        self.want = False  # should be on screen (False while fading out)
        self.vis = 0.0  # 0..1: how far in the fade/slide it is
        self.alpha = -1.0
        self.cur = self.rest = None  # (w, h) now; (x, y, w, h) where it settles
        self.area = (0, 0)  # right edge and top of the primary screen's work area
        self.col = _rgb(STATE_STYLE["idle"][0])  # state colour, gliding to the current state's
        self.col_drawn = ""
        self.glow = 0.0
        self.back = self.back_size = None  # the last screen capture behind the panel
        self.fx: list[tuple] = []  # (item, born, final colour, rise, x, y): fading in
        self.born: dict = {}
        self.new_born: dict = {}
        self.pills: list[list] = []  # [item, base colour, hover level, rect]
        self.mouse = (-1, -1)
        self.dot = self.ring = self.label_item = 0
        self.dot_c = (0, 0)
        self.dot_r = 0.0
        self.bar_h = [0.0] * BARS
        self.last = time.monotonic()
        self.settling = self.hot = False
        self.visible = False
        self.idle_since: float | None = None

        root.update_idletasks()
        self.hwnd = int(root.wm_frame(), 16)
        self._win_styles()
        # Tk activates a window whenever it shows it, so it's shown once, now (it already has
        # the foreground), and stays "shown" from Tk's point of view: hiding it just makes it
        # transparent and parks it off-screen, which never touches focus.
        root.geometry(f"1x1+{OFFSCREEN}+{OFFSCREEN}")
        root.deiconify()
        root.update()
        if prev:
            u32.SetForegroundWindow(prev)

    def px(self, n: float) -> int:
        return max(1, round(n * self.scale))

    def _win_styles(self) -> None:
        """No focus stealing, not in Alt+Tab, not in screenshots, rounded corners."""
        try:
            u32 = ctypes.windll.user32
            hwnd = self.hwnd
            ex = u32.GetWindowLongW(hwnd, -20)
            u32.SetWindowLongW(hwnd, -20, ex | 0x08000000 | 0x00000080 | 0x00000008)  # NOACTIVATE|TOOLWINDOW|TOPMOST
            if not self._capturable(False):
                self.glass = False
                log.debug("Panel can't be excluded from screenshots on this Windows version.")
            for attr, value in ((33, 2), (34, 0x008C7F74)):  # Windows 11: round corners, border colour (BGR)
                v = ctypes.c_int(value)
                ctypes.windll.dwmapi.DwmSetWindowAttribute(ctypes.c_void_p(hwnd), attr, ctypes.byref(v), 4)
            if self.shootable:
                self._capturable(True)
        except Exception as e:
            log.debug("Panel window styles: %s", e)

    def _capturable(self, on: bool) -> bool:
        """Show the panel in screenshots, or leave it out (WDA_EXCLUDEFROMCAPTURE, Win10 2004+)."""
        return bool(ctypes.windll.user32.SetWindowDisplayAffinity(self.hwnd, 0 if on else 0x11))

    # buttons ------------------------------------------------------------------

    @staticmethod
    def _hush() -> None:
        try:
            import tts

            tts.stop()
        except Exception:
            pass

    def _press(self, what: str) -> None:
        self._end_edit(False)
        if what == "cancel":
            self._hush()
        self.ask_text = ""
        self.render()
        cb = on_button
        if cb:
            try:
                cb(what)
            except Exception:
                log.exception("Panel button %s failed.", what)

    def _copy(self) -> None:
        if self.show_text:
            self.root.clipboard_clear()
            self.root.clipboard_append(self.show_text)
            self._set_copied(True)
            self.root.after(1200, lambda: self._set_copied(False))

    def _set_copied(self, on: bool) -> None:
        self.copied = on
        if self.want:
            self.render()

    def _click(self, e) -> None:
        for x0, y0, x1, y1, cb in self.hits:
            if x0 <= e.x <= x1 and y0 <= e.y <= y1:
                cb()
                return

    def _word_at(self, x: int, y: int) -> int | None:
        for i, (x0, y0, x1, y1) in enumerate(self.boxes):
            if x0 <= x <= x1 and y0 <= y <= y1:
                return i
        return None

    def _hover(self, e) -> None:
        self.mouse = (e.x, e.y)
        over_button = any(x0 <= e.x <= x1 and y0 <= e.y <= y1 for x0, y0, x1, y1, _ in self.hits)
        self.c.configure(cursor="hand2" if over_button else "")
        self._set_hover(None if self.is_live else self._word_at(e.x, e.y))

    def _set_hover(self, i: int | None) -> None:
        if i == self.hover:
            return
        self.hover = i
        self.c.delete("hover")
        if i is not None and i != self.edit_at and i < len(self.boxes):
            x0, _, x1, y1 = self.boxes[i]
            if x1 <= x0:
                return
            self.c.create_line(x0, y1, x1, y1, fill=GO, width=self.px(2), tags=("dyn", "hover"))

    # fixing words ---------------------------------------------------------------

    def _double_click(self, e) -> None:
        i = self._word_at(e.x, e.y)
        if i is None or self.is_live or i == self.edit_at:
            return
        if self.edit_at is None:
            editing.set()  # first, so nothing starts while the rest of this runs
            self._hush()
            self.edit_words = list(self.words)
            u32 = ctypes.windll.user32
            u32.GetForegroundWindow.restype = ctypes.c_void_p
            self.focus_back = u32.GetForegroundWindow() or 0
        else:
            self._keep_word()
        self._edit_word(i)

    def _edit_word(self, i: int) -> None:
        self.edit_at = i
        self.hover = None
        self.edit_touched = time.monotonic()
        self.entry_var.set(self.edit_words[i])
        self.render()
        ctypes.windll.user32.SetForegroundWindow(ctypes.c_void_p(self.hwnd))
        self.entry.focus_force()
        self.entry.select_range(0, "end")
        self.entry.icursor("end")

    def _keep_word(self) -> None:
        if self.edit_at is not None:
            self.edit_words[self.edit_at] = " ".join(self.entry_var.get().split())

    def _next_word(self, step: int) -> str:
        self._keep_word()
        self._edit_word((self.edit_at + step) % len(self.edit_words))
        return "break"  # Tab must not move Tk's own focus

    def _typed(self) -> None:
        if self.edit_at is not None:
            self.edit_touched = time.monotonic()
            self.render()

    def _end_edit(self, use: bool) -> None:
        if self.edit_at is None:
            return
        self._keep_word()
        old_words, new_words = self.words, self.edit_words
        old, new = " ".join(old_words), " ".join(w for w in new_words if w)
        self.edit_at, self.edit_words = None, []
        use = use and bool(new) and new != old
        if use:
            self.fixed_before = True
            self.words = new.split()
            self.reply_text = self.act_text = ""
        if self.idle_since is not None:
            self.idle_since = time.monotonic()
        # Give the keyboard back before VIRA acts: "this window" and dictation mean yours, not the panel.
        u32 = ctypes.windll.user32
        u32.GetForegroundWindow.restype = ctypes.c_void_p
        if self.focus_back and u32.GetForegroundWindow() == self.hwnd:
            u32.SetForegroundWindow(ctypes.c_void_p(self.focus_back))
        try:
            if use and on_fix:
                on_fix(old, new, [(a, b) for a, b in zip(old_words, new_words) if a != b and b])
        except Exception:
            log.exception("Couldn't pass on the corrected words.")
        finally:
            editing.clear()
        self.render()

    # drawing --------------------------------------------------------------------

    def _background(self, x: int, y: int, w: int, h: int, recapture: bool = True) -> None:
        """Frosted glass: what's behind the panel, blurred, darkened, lit from the top edge."""
        import numpy as np
        from PIL import Image, ImageEnhance, ImageFilter, ImageTk

        sw, sh = max(8, w // 8), max(6, h // 8)
        back, raw = None, b""
        if self.glass:
            try:
                if recapture or self.back is None or self.back_size != (sw, sh):
                    if self.shootable:  # leave the panel out for just this one look behind it
                        self._capturable(False)
                        ctypes.windll.dwmapi.DwmFlush()
                    try:
                        self.back, self.back_size = _behind(x, y, w, h, sw, sh), (sw, sh)
                    finally:
                        if self.shootable:
                            self._capturable(True)
                back = self.back
                raw = back.tobytes()
            except Exception as e:
                self.glass = False
                log.debug("No glass: %s", e)
        if recapture:
            self.glass_at = time.monotonic()
        key = (w, h, tuple(int(c) // 5 for c in self.col), int(self.glow * 60), raw)
        if key == self.bg_key:
            return
        tint = np.array(TINT, float)
        if back is None:
            img = np.ones((sh, sw, 3)) * tint
        else:
            back = back.filter(ImageFilter.GaussianBlur(3))
            img = np.asarray(ImageEnhance.Color(back).enhance(1.6), float)
            # Brighter behind = darker glass, so the text stays readable over a white page.
            cover = 0.56 + 0.22 * float(img.max(axis=2).mean()) / 255
            img = img * (1 - cover) + tint * cover
        yy, xx = np.mgrid[0:sh, 0:sw].astype(float)
        glow = np.array(self.col)
        a = np.clip(1 - np.hypot(xx, yy * 2) / (self.px(170) / 8), 0, 1) ** 2 * (0.16 * self.glow)
        sheen = np.clip(1 - (yy + xx * 0.12) / (self.px(60) / 8), 0, 1) * 0.07
        img = img * (1 - a[..., None]) + glow * a[..., None]
        img = img * (1 - sheen[..., None]) + 255 * sheen[..., None]
        pic = Image.fromarray(img.clip(0, 255).astype("uint8")).resize((w, h), Image.BICUBIC)
        edge = self.px(1)  # light catching the top edge
        pic.paste(Image.blend(pic.crop((0, 0, w, edge)), Image.new("RGB", (w, edge), "white"), 0.22), (0, 0))
        self.bg_img = ImageTk.PhotoImage(pic, master=self.root)
        self.bg_key = key
        self.c.itemconfigure("bg", image=self.bg_img)

    def _pill(self, x0: int, y0: int, x1: int, y1: int, fill: str) -> None:
        r = min(self.px(8), (y1 - y0) // 2)
        pts = [x0 + r, y0, x1 - r, y0, x1, y0, x1, y0 + r, x1, y1 - r, x1, y1, x1 - r, y1,
               x0 + r, y1, x0, y1, x0, y1 - r, x0, y0 + r, x0, y0]
        item = self.c.create_polygon(pts, smooth=True, fill=fill, tags="dyn")
        mx, my = self.mouse
        self.pills.append([item, _rgb(fill), 1.0 if x0 <= mx <= x1 and y0 <= my <= y1 else 0.0, (x0, y0, x1, y1)])

    def _button(self, x: int, y: int, text: str, cb, fg: str, bg: str = "", right: bool = False) -> int:
        """Draw a button with its left (or right) edge at x; returns its other edge."""
        w = self.f_btn.measure(text) + self.px(20 if bg else 12)
        h = self.px(24)
        x0 = x - w if right else x
        if bg:
            self._pill(x0, y, x0 + w, y + h, bg)
        self.c.create_text(x0 + w // 2, y + h // 2, text=text, font=self.f_btn, fill=fg, tags="dyn")
        self.hits.append((x0, y, x0 + w, y + h, cb))
        return x0 if right else x0 + w

    def _text(self, y: int, text: str, font, fill: str, cut: bool = False, fade: str = "") -> int:
        """Wrapped text across the panel; returns the y below it. cut: MAX_LINES unless the mouse is here."""
        x = self.px(PAD)
        item = self.c.create_text(
            x, y, text=text, font=font, fill=fill, anchor="nw", width=self.px(WIDTH) - 2 * x, tags="dyn"
        )
        if fade:
            self._fade(item, (fade, text), fill, x, y)
        limit = y + MAX_LINES * font.metrics("linespace") + 2
        if cut and not self.inside and self.c.bbox(item)[3] > limit:
            lo, hi = 0, len(text)  # the longest start that fits
            while lo < hi:
                n = (lo + hi + 1) // 2
                self.c.itemconfigure(item, text=text[:n].rstrip() + "…")
                lo, hi = (n, hi) if self.c.bbox(item)[3] <= limit else (lo, n - 1)
            self.c.itemconfigure(item, text=text[:lo].rstrip() + "…")
        return self.c.bbox(item)[3]

    def _fade(self, item, key, fill: str, x: int, y: int) -> None:
        """Make a new text item fade in and rise a little; text that was already shown stays put."""
        now = time.monotonic()
        born = self.born.get(key, now)
        self.new_born[key] = born
        if self.motion and now - born < FADE_S:
            self.fx.append((item, born, _rgb(fill), self.px(4), x, y))

    def _draw_words(self, y: int) -> int:
        fixing = self.edit_at is not None
        words = self.edit_words if fixing else self.words
        left, right = self.px(PAD), self.px(WIDTH - PAD)
        space, line = self.f_words.measure(" "), self.f_words.metrics("linespace")
        places, x, row = [], left, 0  # (x, row, width) of each word
        for i, word in enumerate(words):
            if i == self.edit_at:
                w = max(self.px(40), self.f_words.measure(self.entry_var.get()) + self.px(10))
            else:
                w = self.f_words.measure(word)
            rows = 1 if i == self.edit_at else -(-w // (right - left))  # a very long word (a link) wraps
            w = min(w, right - left)
            if x > left and x + w > right:
                x, row = left, row + 1
            places.append((x, row, w))
            row += max(rows, 1) - 1
            x += w + space
        # Long: only the end, which is what you're saying now. All of it when you point at it.
        first = 0 if fixing or self.inside else max(0, row + 1 - MAX_LINES)
        for i, ((wx, wrow, w), word) in enumerate(zip(places, words)):
            if wrow < first:
                self.boxes.append((-1, -1, -1, -1))
                continue
            wy = y + (wrow - first) * line
            if i == self.edit_at:
                self.c.coords(self.entry_item, wx, wy)
                self.c.itemconfigure(self.entry_item, state="normal", width=w, height=line)
            else:
                fill = GO if fixing and word != self.words[i] else FG
                item = self.c.create_text(
                    wx, wy, text=word, font=self.f_words, anchor="nw", width=right - left, tags="dyn", fill=fill
                )
                self._fade(item, ("w", i, word), fill, wx, wy)
            self.boxes.append((wx, wy, wx + w, wy + line))
        y += (row + 1 - first) * line
        if self.is_live:
            x = min(x, right)
            self.caret = self.c.create_rectangle(
                x, y - line + self.px(4), x + self.px(2), y - self.px(3), fill=GO, width=0, tags="dyn"
            )
        return y

    def render(self) -> None:
        c, px = self.c, self.px
        c.delete("dyn")
        self.hits, self.boxes, self.caret, self.hover = [], [], 0, None
        self.fx, self.pills, self.new_born = [], [], {}
        label, color = STATE_STYLE[self.state][1] or _assistant_name(), _hex(self.col)
        slim = not (self.words or self.reply_text or self.show_text or self.act_text or self.ask_text)
        full = px(SLIM if slim else WIDTH)
        w, left, right = full, px(PAD), px(WIDTH - PAD)

        # header: a pulsing dot and the state, the moving line, then Stop and close
        mid, dr = px(17), px(14)
        self.dot_c = (left + px(4), mid)
        self.ring = c.create_oval(0, 0, 0, 0, outline=color, width=px(1), state="hidden", tags="dyn")
        self.dot = c.create_oval(0, 0, 0, 0, fill=color, width=0, tags="dyn")
        self.label_item = c.create_text(
            left + dr, mid, text=label, font=self.f_state, fill=color, anchor="w", tags="dyn"
        )
        edge = full - px(6)
        if self.inside:
            edge = self._button(edge, mid - px(12), "✕", self.hide, SOFT, right=True)
        if self.state in ("thinking", "speaking"):
            edge = self._button(edge, mid - px(12), "Stop", lambda: self._press("cancel"), SOFT, right=True)
        x0 = left + dr + self.f_state.measure("Listening") + px(12)  # fixed, so the line doesn't jump between states
        self.bars, self.bar_mid = [], mid
        if self.inside and self.words and not self.is_live and self.edit_at is None and not self.fixed_before:
            c.create_text(x0, mid, text="Double-click a word to fix it", font=self.f_small, fill=SOFT,
                          anchor="w", tags="dyn")
        elif self.state != "idle":
            step = px(4)
            for k in range(min(BARS, (edge - px(4) - x0) // step)):
                x = x0 + k * step
                self.bars.append(
                    c.create_line(x, mid, x, mid + 1, fill=color, width=px(2), capstyle="round", tags="dyn")
                )
        y = px(34)

        if self.words:
            y = self._draw_words(y)
            if self.edit_at is not None:
                y += px(8)
                x = self._button(left, y, "Use these words", lambda: self._end_edit(True), GO_TEXT, GO)
                x = self._button(x + px(6), y, "Cancel", lambda: self._end_edit(False), FG, QUIET)
                c.create_text(x + px(10), y + px(12), text="Tab: next word", font=self.f_small, fill=SOFT,
                              anchor="w", tags="dyn")
                y += px(24)
        if self.edit_at is None:
            c.itemconfigure(self.entry_item, state="hidden")

        if self.reply_text:
            y = self._text(y + px(5 if self.words else 0), self.reply_text, self.f_reply, SOFT, cut=True, fade="reply")
        if self.show_text:
            y += px(8)
            line = self.f_mono.metrics("linespace")
            per_row = max(10, (right - left - px(20)) // self.f_mono.measure("0"))
            rows = sum(1 + len(ln) // per_row for ln in self.show_text.splitlines()) or 1
            h = min(rows, 18) * line + px(16)
            c.coords(self.show_item, left, y)
            c.itemconfigure(self.show_item, state="normal", width=right - left, height=h)
            y += h + px(6)
            self._button(right, y, "Copied" if self.copied else "Copy", self._copy, FG, QUIET, right=True)
            y += px(24)
        else:
            c.itemconfigure(self.show_item, state="hidden")
        if self.act_text:
            y = self._text(y + px(5), self.act_text, self.f_small, STATE_STYLE["speaking"][0], cut=True, fade="act")
        if self.ask_text:
            y = self._text(y + px(8), self.ask_text, self.f_reply, WARN, fade="ask") + px(8)
            x = self._button(left, y, "Go ahead", lambda: self._press("approve"), GO_TEXT, GO)
            self._button(x + px(6), y, "Cancel", lambda: self._press("cancel"), FG, QUIET)
            y += px(24)

        h = px(34) if slim else y + px(11 if y > px(34) else 0)
        x, top = self._corner(w)
        self.rest = (x, top, w, h)
        self._background(x, top, w, h)
        c.create_image(0, 0, image=self.bg_img, anchor="nw", tags=("dyn", "bg"))
        c.tag_lower("bg")
        self.born = self.new_born
        fresh = not self.visible
        if fresh:  # appears at its final size, then fades and slides in
            self.motion = _animations_on()
            self.cur, self.vis, self.alpha, self.visible = (w, h), 0.0, -1.0, True
        self.want = True
        self._animate()
        self._frame(0.0)
        if fresh:
            self.last = time.monotonic()  # drawing it took a while; the fade starts now

    def _frame(self, dt: float) -> None:
        """One step of showing, hiding and resizing: eased, and the window follows."""
        if not self.visible or not self.rest:
            return
        if not self.motion:
            dt = 10.0  # no animations: straight there
        self.vis = min(1.0, self.vis + dt / 0.24) if self.want else max(0.0, self.vis - dt / 0.18)
        e = _out(self.vis) if self.want else _inout(self.vis)
        k = 1 - math.exp(-dt * 14)
        tw, th = self.rest[2], self.rest[3]
        cw, ch = self.cur
        cw = tw if abs(tw - cw) < 1 else cw + (tw - cw) * k
        ch = th if abs(th - ch) < 1 else ch + (th - ch) * k
        self.cur = (cw, ch)
        w, h = round(cw), round(ch)
        right, top = self.area
        self._move(right - w - self.px(MARGIN), top + self.px(MARGIN) - round((1 - e) * self.px(12)), w, h)
        if abs(e - self.alpha) > 0.004:
            self.root.attributes("-alpha", e)
            self.alpha = e
        self.settling = 0.0 < self.vis < 1.0 or (w, h) != (tw, th)
        if not self.want and self.vis <= 0.0:
            self.root.attributes("-alpha", 0.0)
            self._move(OFFSCREEN, OFFSCREEN, 1, 1)
            self.visible = self.inside = self.settling = False
            self.alpha = 0.0

    def _animate(self, dt: float = 0.0) -> None:
        """Everything that moves inside the panel. dt: seconds since the last frame (0 = just drawn)."""
        t, px, c = time.monotonic(), self.px, self.c
        cdt = dt if self.motion else 10.0
        hot = self.state != "idle"

        # the state colour and glow glide to the new state's
        want_col = _rgb(STATE_STYLE[self.state][0])
        want_glow = 0.0 if self.state == "idle" else 1.0
        if cdt:
            k = 1 - math.exp(-cdt * 9)
            self.col, self.glow = _mix(self.col, want_col, k), self.glow + (want_glow - self.glow) * k
        gliding = max(abs(a - b) for a, b in zip(self.col, want_col)) > 0.6 or abs(self.glow - want_glow) > 0.01
        if not gliding:
            self.col, self.glow = list(want_col), want_glow
        colour = _hex(self.col)
        if (gliding or colour != self.col_drawn) and self.rest:
            self.col_drawn = colour
            c.itemconfigure(self.label_item, fill=colour)
            self._background(*self.rest, recapture=False)
        hot = hot or gliding

        # your voice, or a ripple: bars rise fast and fall slowly
        lv = 0.0
        if self.state == "listening":
            got = list(_levels)
            self.peak = max(0.02, max(got), self.peak * 0.985)
            hs = [min(1.0, v / self.peak) ** 0.7 for v in got]
            lv = hs[-1]
        elif self.state == "thinking":
            at = (t * 0.7 % 1.3 - 0.15) * BARS
            hs = [0.75 * math.exp(-((k - at) / 3.0) ** 2) for k in range(BARS)]
        elif self.state == "speaking":
            hs = [abs(math.sin(k * 0.55 + t * 7) * math.sin(k * 0.21 - t * 3.1)) * 0.8 for k in range(BARS)]
        else:
            hs = [0.0] * BARS
        half = px(7)
        for k, item in enumerate(self.bars):
            if dt:
                cur = self.bar_h[k]
                self.bar_h[k] = cur + (hs[k] - cur) * (1 - math.exp(-dt * (32 if hs[k] > cur else 9)))
            x = c.coords(item)[0]
            d = max(0.5, self.bar_h[k] * half)
            c.coords(item, x, self.bar_mid - d, x, self.bar_mid + d)
            c.itemconfigure(item, fill=colour)

        # the dot beats with your voice, breathes while thinking; a ripple leaves it
        if self.dot:
            goal = px(3) + {
                "listening": px(3) * lv, "thinking": px(1.6) * (0.5 + 0.5 * math.sin(t * 3.4)),
                "speaking": px(1.0) * (0.5 + 0.5 * math.sin(t * 9)),
            }.get(self.state, 0.0)
            if dt:
                self.dot_r += (goal - self.dot_r) * (1 - math.exp(-dt * 20))
            cx, cy = self.dot_c
            r = self.dot_r or goal
            c.coords(self.dot, cx - r, cy - r, cx + r, cy + r)
            c.itemconfigure(self.dot, fill=colour)
            if self.state != "idle" and self.motion:
                e = _out((t / 1.6) % 1.0)
                rr = r + px(9) * e
                c.coords(self.ring, cx - rr, cy - rr, cx + rr, cy + rr)
                c.itemconfigure(self.ring, state="normal", outline=_hex(_mix(self.col, TINT, e ** 0.6)))
            else:
                c.itemconfigure(self.ring, state="hidden")

        if self.caret:  # a soft blink, not on/off
            c.itemconfigure(self.caret, fill=_hex(_mix(TINT, _rgb(GO), 0.5 + 0.5 * math.cos(t * 5.7))))
            hot = True

        # new words and lines fade in and rise
        if self.fx:
            keep = []
            for item, born, final, rise, bx, by in self.fx:
                p = (t - born) / FADE_S
                if p >= 1:
                    c.itemconfigure(item, fill=_hex(final))
                    c.coords(item, bx, by)
                    continue
                e = _out(max(0.0, p))
                c.itemconfigure(item, fill=_hex(_mix(TINT, final, e)))
                c.coords(item, bx, by + rise * (1 - e))
                keep.append((item, born, final, rise, bx, by))
            self.fx = keep
            hot = True

        # buttons brighten under the mouse
        mx, my = self.mouse
        for pill in self.pills:
            item, base, lvl, (x0, y0, x1, y1) = pill
            goal = 1.0 if x0 <= mx <= x1 and y0 <= my <= y1 else 0.0
            new = goal if not cdt else lvl + (goal - lvl) * (1 - math.exp(-cdt * 16))
            if abs(new - lvl) > 0.004 or not dt:
                pill[2] = new
                c.itemconfigure(item, fill=_hex(_mix(base, [255.0] * 3, 0.22 * new)))
            hot = hot or abs(goal - new) > 0.01
        self.hot = hot

    def _corner(self, w: int) -> tuple[int, int]:
        """Where a panel this wide goes: the primary screen's top-right corner.

        Tk's own deiconify() activates the window (stealing focus from what you're typing in
        and confusing look_at_screen's "front window"), so _move() uses SetWindowPos instead.
        """
        m = self.px(MARGIN)
        right, top = self.root.winfo_screenwidth(), 0
        try:
            import winutil

            u32 = ctypes.windll.user32
            u32.MonitorFromPoint.restype = ctypes.c_void_p
            hmon = u32.MonitorFromPoint(winutil.wintypes.POINT(0, 0), 1)  # MONITOR_DEFAULTTOPRIMARY
            info = winutil._monitor_info(hmon)
            if info:
                _, top, right, _ = info[1]  # work area (excludes the taskbar)
        except Exception as e:
            log.debug("Primary monitor lookup: %s", e)
        self.area = (right, top)
        return right - w - m, top + m

    def _move(self, x: int, y: int, w: int, h: int) -> None:
        if self.geom == (x, y, w, h):
            return
        self.geom = (x, y, w, h)
        self.root.geometry(f"{w}x{h}+{x}+{y}")
        self.root.update_idletasks()
        # HWND_TOPMOST, SWP_NOACTIVATE: on top of everything, without taking focus.
        ctypes.windll.user32.SetWindowPos(self.hwnd, ctypes.c_void_p(-1), x, y, w, h, 0x0010)

    def hide(self) -> None:
        """Fade out (and park off-screen when it's gone)."""
        self._end_edit(False)
        self.want = False
        self.inside = False

    # events -------------------------------------------------------------------

    def _set_show(self, text: str) -> None:
        self.show_text = text
        self.show_box.configure(state="normal")
        self.show_box.delete("1.0", "end")
        self.show_box.insert("1.0", text)
        self.show_box.configure(state="disabled")

    def handle(self, kind: str, args: tuple) -> None:
        busy = self.edit_at is not None  # never change the words under your cursor
        if kind == "state":
            name = args[0] if args[0] in STATE_STYLE else "idle"
            if name != "idle" and self.state == "idle" and not busy:  # a new conversation: start clean
                self.words, self.is_live, self.before_live = [], False, None
                self.reply_text = self.act_text = ""
                self._set_show("")
                _levels.extend([0.0] * BARS)
                self.born = {}
            self.state = name
            self.idle_since = time.monotonic() if name == "idle" else None
            if name == "listening":
                self.stale = True
            if name == "idle":
                self.ask_text = ""
                self.is_live = False
            if name != "idle" or self.want:
                self.render()
        elif kind == "live":
            text = args[0]
            if busy or self.state == "idle":
                return
            if text:
                if not self.is_live:
                    self.before_live = (self.words, self.reply_text, self.act_text)
                    self.reply_text = self.act_text = ""
                self.words, self.is_live = text.split(), True
            elif self.is_live:
                self.words, self.reply_text, self.act_text = self.before_live
                self.is_live = False
            else:
                return
            self.render()
        elif kind == "heard":
            words = args[0].split()
            if busy or (words == self.words and not self.is_live and not self.stale):
                return  # said twice about the same turn: keep what's below it
            self.words, self.is_live, self.stale = words, False, False
            self.reply_text = self.act_text = ""
            self._set_show("")
            self.render()
        elif kind == "reply":
            text, show = args
            self.reply_text = text
            if show:
                self._set_show(show.strip())
            self.render()
        elif kind == "action":
            self.act_text = args[0]
            self.render()
        elif kind == "pending":
            text = f"Waiting for your OK: {args[0]}" if args[0] else ""
            if text != self.ask_text:
                self.ask_text = text
                self.render()

    def tick(self) -> None:
        try:
            while True:
                kind, args = _q.get_nowait()
                self.handle(kind, args)
        except queue.Empty:
            pass
        now = time.monotonic()
        dt, self.last = min(0.1, now - self.last), now
        if self.visible:
            x, y, w, h = self.geom
            mx, my = self.root.winfo_pointerxy()
            inside = x <= mx < x + w and y <= my < y + h
            if inside != self.inside:
                self.inside = inside
                self.render()
            elif self.glass and not self.shootable and self.want and now - self.glass_at > GLASS_EVERY_S:
                self._background(*self.rest)
            if inside and self.idle_since is not None:
                self.idle_since = now  # you're reading it
        if self.edit_at is not None:
            if now - self.edit_touched > EDIT_IDLE_S:
                self._end_edit(False)
        elif self.want and self.idle_since is not None and not self.ask_text:
            if now - self.idle_since > (HIDE_AFTER_SHOWN_S if self.show_text else HIDE_AFTER_S):
                self.hide()
        if self.visible:
            self._frame(dt)
            self._animate(dt)
        else:
            self.hot = False

    def loop(self) -> None:
        def again() -> None:
            wait = 1000  # after an error: carry on, but don't fill the log
            try:
                self.tick()
                wait = (16 if self.hot or self.settling else 33) if self.visible else 50
            finally:
                self.root.after(wait, again)

        # An error in a callback would only be printed by Tk, leaving a dead panel on screen.
        def broke(*exc) -> None:
            log.error("Panel error.", exc_info=exc)
            editing.clear()

        self.root.report_callback_exception = broke
        self.root.after(50, again)
        self.root.mainloop()
