"""Voice conversation: listen -> Gemini hears and answers -> Gemini speaks, until you stop talking.

While VIRA talks, the mic stays open: start speaking over it (barge-in) and it
stops and listens to you. Tools marked 'confirm: true' in config.yaml are only
run after you say yes. Every exchange is saved to data/logs/ (see memory.py).

The mic is shared with the clap detector: vira.py feeds its audio blocks into
TAP while a conversation is running, so only one input stream is ever open.

Your words show on the panel (hud.py) while you talk. If you double-click one to fix it, nothing
new is said or done until you finish; the corrected words are then answered as a new turn.
When run outside vira.py (e.g. `python launcher.py`), a stream is opened here.
"""

from __future__ import annotations

import logging
import queue
import re
import threading
import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np
import sounddevice as sd

import dictation
import guard
import hud
import memory
import screenwords
import status
import tts
from hud import editing as _editing

log = logging.getLogger("vira.conversation")

# --- tuning ------------------------------------------------------------------
IDLE_TIMEOUT_S = 30.0  # the conversation ends after this long without you saying anything understandable
SILENCE_END_S = 0.8  # quiet after speech = finished sentence (0.55 cut people off: "find files for", "put the compose button and put")
MAX_UTTERANCE_S = 25.0  # hard cap on one recording
PRE_ROLL_S = 0.35  # audio kept from just before speech started (avoids clipped first words)
CALIBRATE_S = 0.15  # brief room-noise check when noise floor is stale
CALIBRATE_MAX_NOISE = 0.003  # louder than this may be you already talking, not the room: don't trust it
NOISE_STALE_S = 20.0  # skip recalibration if we calibrated recently
SPEECH_START_RATIO = 3.2  # speech starts at noise * this ...
SPEECH_MIN_RMS = 0.005  # ... but never below this (300-3400 Hz voice band)
SPEECH_END_RATIO = 1.9  # quiet again when below noise * this (min SPEECH_MIN_RMS / 2)
MIN_SPEECH_S = 0.22  # ignore blips shorter than this (a cough, a door)
CONTINUATION_WAIT_S = 0.40  # after wake phrase, detect if user kept talking ("wake up vira, ...")
CONTINUATION_MIN_S = 0.12  # speech duration within CONTINUATION_WAIT_S that triggers one-shot capture
MAX_TOOL_ROUNDS = 5  # max chained tool hops in a single spoken turn
# Barge-in: talking over VIRA. Speakers leak into the mic, so the bar is set
# relative to how loud VIRA's own voice sounds there (measured as it starts).
BARGE_IN = True  # overridden by 'barge_in:' in config.yaml
BARGE_WARMUP_S = 0.6  # listen to VIRA's own echo this long before allowing barge-in
BARGE_ECHO_RATIO = 2.2  # you must be this many times louder than the echo...
BARGE_MIN_RMS = 0.02  # ...and at least this loud
BARGE_MIN_S = 0.3  # ...for this long
LIVE_EVERY_S = 0.45  # how often your words so far are written on the panel while you talk
LIVE_MIN_S = 0.5  # ...once there is this much to go on
LIVE_QUIET_S = 0.3  # ...but not once you've been quiet this long: the finished recording comes next
FIX_MAX_AGE_S = 60.0  # corrected words nobody could act on by now are dropped
BARGE_KEEP_S = 1.0  # audio kept from before the barge-in so your first words aren't lost
YES_RE = re.compile(
    r"\b(yes|yeah|yep|yup|sure|go ahead|do it|proceed|confirm(ed)?|affirmative|please do|ok(ay)?|go for it)\b",
    re.IGNORECASE,
)
NO_RE = re.compile(r"\b(no|nope|don'?t|do not|cancel|stop|wait|hold on|never ?mind)\b", re.IGNORECASE)
# Saying one of these always ends the conversation (Gemini's own 'end' flag covers other wordings).
GOODBYE_RE = re.compile(
    r"\b(good ?bye|that'?s all|stop listening|go to sleep|thanks,? that'?s it|that will be all|dismissed)\b",
    re.IGNORECASE,
)


def _name() -> str:
    import config

    return config.assistant_name()


def is_goodbye(heard: str) -> bool:
    """True if this ends the conversation. "Bye" alone counts only with the assistant's name."""
    import config

    s = config.load_settings()
    names = "|".join(re.escape(n) for n in (s.name, *s.name_sounds_like))
    return bool(GOODBYE_RE.search(heard) or re.search(rf"\bbye,? ({names})(?!\w)", heard, re.I))


def _starts_dictation(heard: str) -> bool:
    import config

    return bool(dictation.START_RE.match(config.drop_name(heard)))


class MicTap:
    """A queue of mic blocks. vira.py pushes into it while `active` is set."""

    def __init__(self) -> None:
        self.active = threading.Event()
        self._q: queue.Queue[np.ndarray] = queue.Queue(maxsize=2000)
        self.sample_rate = 44100

    def push(self, block: np.ndarray) -> None:
        if self.active.is_set():
            try:
                self._q.put_nowait(block.copy())
            except queue.Full:
                pass

    def get(self, timeout: float) -> np.ndarray | None:
        try:
            return self._q.get(timeout=timeout)
        except queue.Empty:
            return None

    def drain(self) -> None:
        while True:
            try:
                self._q.get_nowait()
            except queue.Empty:
                return


TAP = MicTap()  # set up by vira.py; used when a conversation runs inside it
_brain = None  # kept across conversations so VIRA remembers earlier turns
_last_noise = 0.0015  # room noise from the latest calibration (voice band)
_last_noise_ts = 0.0
_busy = threading.Lock()

# Presses of the panel's Go ahead / Stop / Cancel buttons, for the conversation loop.
_buttons: queue.Queue = queue.Queue()
hud.on_button = _buttons.put


@dataclass
class Fix:
    """Words corrected on the panel."""

    was: str
    said: str
    changes: list[tuple[str, str]]  # (wrong word, right word)
    at: float = field(default_factory=time.monotonic)


_fixes: queue.Queue[Fix] = queue.Queue()
on_wanted = None  # set by vira.py: starts a conversation for words corrected after the last one ended


def _on_fix(was: str, said: str, changes: list) -> None:
    log.info("Corrected on the panel: %r -> %r", was, said)
    _fixes.put(Fix(was, said, changes))
    if not _busy.locked():
        threading.Thread(target=on_wanted or converse, name="corrected", daemon=True).start()


hud.on_fix = _on_fix


def _corrected() -> bool:
    """Wait while a word is being fixed on the panel; True if there are corrected words to act on."""
    while _editing.is_set():
        time.sleep(0.03)
    return not _fixes.empty()


def _take_fix() -> Fix | None:
    """The latest corrected words, if any (waits while a word is being fixed)."""
    fix = None
    while _corrected():
        fix = _fixes.get_nowait()
    return fix if fix and time.monotonic() - fix.at < FIX_MAX_AGE_S else None


def _learn_from(fix: Fix) -> None:
    """Remember names you corrected; learned.py ignores ordinary words."""
    try:
        import config
        import learned

        known = [*config.load_settings().vocabulary, *screenwords.words(0)]
        for wrong, right in fix.changes:
            note = learned.learn_correction(wrong, right, fix.said, [fix.was], known)
            if note:
                hud.action(note)
    except Exception:
        log.exception("Could not learn from the corrected words.")


class _LiveWords:
    """Writes your words on the panel while you talk, using whisper on this PC only."""

    def __init__(self, rate: int) -> None:
        self.rate = rate
        self.next = 0.0
        self.shown = self.closed = False
        self.busy = threading.Event()
        self.lock = threading.Lock()  # nothing may be shown after close()
        try:
            import config

            s = config.load_settings()
            self.on = s.hud and s.live_words
        except Exception:
            self.on = False

    def offer(self, frames: list[np.ndarray], total_s: float, quiet_s: float) -> None:
        """Called for each block while you talk; now and then, recognises what's there so far."""
        now = time.monotonic()
        if not self.on or self.busy.is_set() or now < self.next or total_s < LIVE_MIN_S or quiet_s > LIVE_QUIET_S:
            return
        self.next = now + LIVE_EVERY_S
        self.busy.set()
        threading.Thread(target=self._run, args=(list(frames),), name="live-words", daemon=True).start()

    def _run(self, frames: list[np.ndarray]) -> None:
        try:
            import hearing
            from brain import to_wav_bytes

            said = hearing.live(to_wav_bytes(np.concatenate([f.reshape(-1) for f in frames]), self.rate))
            with self.lock:
                if said and not self.closed:
                    self.shown = True
                    hud.live(said)
        except Exception:
            log.debug("Live words failed.", exc_info=True)
        finally:
            self.busy.clear()

    def close(self) -> None:
        with self.lock:
            self.closed = True


def _take_button() -> str:
    try:
        return _buttons.get_nowait()
    except queue.Empty:
        return ""


def _take_stop() -> bool:
    """True (and consumed) if Stop/Cancel is the next press; leaves a Go ahead in the queue."""
    with _buttons.mutex:
        if _buttons.queue and _buttons.queue[0] == "cancel":
            _buttons.queue.popleft()
            return True
    return False


def _rms(block: np.ndarray) -> float:
    b = block.astype(np.float64).reshape(-1)
    return float(np.sqrt(np.mean(b * b))) if b.size else 0.0


class _VoiceMeter:
    """Measure speech-band energy (300-3400 Hz) to ignore PC fans, hums, and desk knocks."""

    def __init__(self, sample_rate: int) -> None:
        self._sos = None
        self._zi = None
        if sample_rate >= 8000:
            try:
                from scipy.signal import butter, sosfilt_zi

                self._sos = butter(4, [300.0, 3400.0], btype="bandpass", fs=sample_rate, output="sos")
                self._zi = sosfilt_zi(self._sos) * 0.0
            except Exception:
                self._sos = None

    def reset(self) -> None:
        if self._sos is not None:
            from scipy.signal import sosfilt_zi

            self._zi = sosfilt_zi(self._sos) * 0.0

    def level(self, block: np.ndarray) -> float:
        b = block.astype(np.float64).reshape(-1)
        if not b.size:
            return 0.0
        if self._sos is not None:
            from scipy.signal import sosfilt

            b, self._zi = sosfilt(self._sos, b, zi=self._zi)
        return float(np.sqrt(np.mean(b * b)))


def _beep(freq: float = 880.0, dur: float = 0.09) -> None:
    """Short tone meaning 'I'm listening'."""
    rate = 44100
    t = np.arange(int(rate * dur)) / rate
    tone = 0.18 * np.sin(2 * np.pi * freq * t) * np.hanning(t.size)
    try:
        sd.play(tone.astype(np.float32), rate)
        sd.wait()
    except Exception as e:
        log.debug("beep failed: %s", e)


def _working_chime() -> None:
    """Subtle non-blocking 2-note chime played while tools execute (no dead air)."""
    def _play() -> None:
        rate = 44100
        seg = int(rate * 0.055)
        t = np.arange(seg) / rate
        env = np.hanning(seg)
        n1 = 0.08 * np.sin(2 * np.pi * 520.0 * t) * env
        n2 = 0.08 * np.sin(2 * np.pi * 660.0 * t) * env
        gap = np.zeros(int(rate * 0.025), dtype=np.float64)
        tone = np.concatenate([n1, gap, n2]).astype(np.float32)
        try:
            sd.play(tone, rate)
            sd.wait()
        except Exception:
            pass

    threading.Thread(target=_play, name="chime", daemon=True).start()


class _Source:
    """Reads blocks from TAP if vira.py is feeding it, else from its own stream."""

    def __init__(self) -> None:
        self._stream: sd.InputStream | None = None
        self.uses_tap = TAP.active.is_set()
        if self.uses_tap:
            self.rate = TAP.sample_rate
        else:
            self.rate = 44100
            self._blocksize = int(self.rate * 0.04)
            self._stream = sd.InputStream(
                samplerate=self.rate, channels=1, dtype="float32", blocksize=self._blocksize
            )
            self._stream.start()

    def read(self, timeout: float = 1.0) -> np.ndarray | None:
        if self._stream is not None:
            data, _ = self._stream.read(self._blocksize)
            return data
        return TAP.get(timeout)

    def flush(self) -> None:
        """Throw away buffered audio (e.g. VIRA's own voice picked up while speaking)."""
        if self._stream is not None:
            avail = self._stream.read_available
            if avail:
                self._stream.read(avail)
        else:
            TAP.drain()

    def close(self) -> None:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()


def _peek_continuation(src: _Source, meter: _VoiceMeter) -> list[np.ndarray] | None:
    """Right after a wake phrase, check if the user kept speaking their command in one breath."""
    meter.reset()
    thr = max(_last_noise * SPEECH_START_RATIO, SPEECH_MIN_RMS)
    frames: list[np.ndarray] = []
    speech_s = 0.0
    heard_s = 0.0
    deadline = time.monotonic() + CONTINUATION_WAIT_S + 0.5
    while heard_s < CONTINUATION_WAIT_S and time.monotonic() < deadline:
        b = src.read(0.1)
        if b is None:
            continue
        dur = len(b) / src.rate
        heard_s += dur
        frames.append(b)
        if meter.level(b) >= thr:
            speech_s += dur
    if speech_s >= CONTINUATION_MIN_S:
        log.info("One-shot wake command detected (%.2fs speech); skipping greeting.", speech_s)
        return frames
    return None


def record_utterance(
    src: _Source,
    already: list[np.ndarray] | None = None,
    meter: _VoiceMeter | None = None,
    deadline: float | None = None,
) -> np.ndarray | None:
    """Wait for speech, record until you pause, return float32 mono audio (None = silence).

    already: audio of speech that has started (a barge-in or one-shot wake); recording carries on.
    deadline: time.monotonic() by which speech must start (default IDLE_TIMEOUT_S from now).
    """
    global _last_noise, _last_noise_ts
    meter = meter or _VoiceMeter(src.rate)
    meter.reset()
    now_mono = time.monotonic()
    held: deque[np.ndarray] = deque()  # calibration audio, replayed below so your first word isn't lost
    unsure = False  # the noise reading may have been speech: work out the room while recording
    if already or (now_mono - _last_noise_ts) < NOISE_STALE_S:
        noise = _last_noise
    else:
        # Measure the room briefly so thresholds suit the current noise level.
        noise_samples: list[float] = []
        heard_s = 0.0
        give_up = time.monotonic() + CALIBRATE_S + 1.5
        while heard_s < CALIBRATE_S and time.monotonic() < give_up:
            b = src.read()
            if b is not None:
                held.append(b)
                noise_samples.append(meter.level(b))
                heard_s += len(b) / src.rate
        # Low percentile: robust if you start talking right after the beep.
        noise = float(np.percentile(noise_samples, 20)) if noise_samples else 0.0015
        if noise > CALIBRATE_MAX_NOISE:
            unsure = True
            noise = CALIBRATE_MAX_NOISE
        meter.reset()  # the held blocks are measured again below
        _last_noise = noise
        _last_noise_ts = time.monotonic()
    start_thr = max(noise * SPEECH_START_RATIO, SPEECH_MIN_RMS)
    end_thr = max(noise * SPEECH_END_RATIO, SPEECH_MIN_RMS / 2)

    block_s = 0.04
    pre_roll: deque[np.ndarray] = deque(maxlen=max(1, int(PRE_ROLL_S / block_s)))
    frames: list[np.ndarray] = list(already or [])
    speaking = bool(already)
    speech_s = sum(len(f) for f in frames) / src.rate
    quiet_s = 0.0
    recent: deque[float] = deque(maxlen=int(1.0 / block_s))  # levels over the last second
    peak = 0.0
    if deadline is None:
        deadline = time.monotonic() + IDLE_TIMEOUT_S
    if speaking:
        screenwords.refresh()
    live = _LiveWords(src.rate)

    while True:
        # A panel button, or a word being fixed: let the loop handle it.
        if not speaking and (not _buttons.empty() or _editing.is_set() or not _fixes.empty()):
            return np.zeros(0, dtype=np.float32)
        b = held.popleft() if held else src.read()
        if b is None:
            if not speaking and time.monotonic() > deadline:
                return None
            continue
        dur = len(b) / src.rate
        level = meter.level(b)
        hud.level(level)
        if not speaking:
            pre_roll.append(b)
            if level >= start_thr:
                speaking = True
                screenwords.refresh()  # read the screen while you talk, so it costs no time
                frames.extend(pre_roll)
                speech_s = dur
            elif time.monotonic() > deadline:
                return None
            else:
                # Slowly track quiet room noise while waiting so _last_noise stays fresh.
                if level < start_thr * 0.7:
                    _last_noise = 0.92 * _last_noise + 0.08 * level
                    _last_noise_ts = time.monotonic()
                    start_thr = max(_last_noise * SPEECH_START_RATIO, SPEECH_MIN_RMS)
                    end_thr = max(_last_noise * SPEECH_END_RATIO, SPEECH_MIN_RMS / 2)
            continue
        frames.append(b)
        if unsure:
            # Speech dips between syllables; a fan doesn't. So the quietest moment of the last
            # second shows the room's real level, and a loud room can't keep the recording open.
            recent.append(level)
            peak = max(peak, level)
            if len(recent) == recent.maxlen:
                end_thr = max(_last_noise * SPEECH_END_RATIO, SPEECH_MIN_RMS / 2, min(recent) * SPEECH_END_RATIO)
        if level >= end_thr:
            speech_s += dur
            quiet_s = 0.0
        else:
            quiet_s += dur
        total = sum(len(f) for f in frames) / src.rate
        if quiet_s >= SILENCE_END_S or total >= MAX_UTTERANCE_S:
            break
        live.offer(frames, total, quiet_s)
    live.close()

    if unsure and quiet_s >= SILENCE_END_S:
        _last_noise = float(np.median(list(recent)[-int(SILENCE_END_S / block_s):]))
        _last_noise_ts = time.monotonic()
        if peak < _last_noise * SPEECH_END_RATIO:  # steady noise all along, nobody spoke
            return np.zeros(0, dtype=np.float32)
    if speech_s < MIN_SPEECH_S:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate([f.reshape(-1) for f in frames]).astype(np.float32)


def _get_brain():
    global _brain
    if _brain is None:
        import gemini

        if gemini.api_key():
            from brain import Brain

            _brain = Brain()
        else:
            from offline import OfflineBrain

            _brain = OfflineBrain()
        log.info("Brain: %s", _brain.describe())
    return _brain


FAILED_REPLY = "Sorry sir, that didn't work."


def _run_calls(calls, heard: str = "") -> list:
    """Run the config.yaml tools the model asked for. Returns a runner.ToolResult per call."""
    import config
    import runner

    tools = config.load_tools()
    results = []
    for call in calls:
        tool = tools.get(call.name)
        if tool is None:
            log.warning("Model asked for unknown tool %r", call.name)
            results.append(runner.ToolResult(call.name, ok=False, error="no such tool"))
            continue
        args, typing_note, refuse = dictation.check_typing(call.name, call.args, heard)
        if refuse:
            log.warning("Refused %s: %s", call.name, refuse)
            results.append(runner.ToolResult(call.name, ok=False, error=refuse))
            continue
        call.args = args
        print(f"Tool:   {call.name} {call.args or ''}", flush=True)
        hud.action(" ".join([call.name.replace("_", " "), *(str(v) for v in (call.args or {}).values() if str(v).strip())]))
        result = runner.run_tool(tool, call.args)
        dictation.note_typed(call.name, call.args, result.ok)
        if typing_note and result.ok:  # e.g. typed but didn't press Enter: say so, don't pretend it was sent
            hud.action(typing_note)
            result.outputs.append(f"(You {typing_note}.)")
            result.speak_up = True
        import learned

        note = learned.note_result(call.name, call.args, result.ok, heard)
        if note:  # a corrected name: tell the model so VIRA can mention it
            log.info("%s", note)
            hud.action(note)
            result.outputs.append(f"({note}, and will use it from now on.)")
        for out in result.outputs:
            log.info("Tool %s returned: %s", call.name, out[:200])
        results.append(result)
        if guard.is_blocked():
            break  # the calls after it wait for the same yes
    return results


@dataclass
class PendingConfirmation:
    """Destructive tool call(s) paused mid-chain waiting for the user to say yes."""

    heard: str
    calls: list
    summary: str
    prior_rounds: list[tuple[list, list]] = field(default_factory=list)


def _to_confirm(calls, heard: str = "", outside: bool = False, seen: str = "") -> list[tuple]:
    """The calls that need a yes, as (call, question). question is '' if the model's own wording will do.

    outside: text from emails, web pages, the screen... was read, so guard.py's list applies too.
    """
    import config

    tools = config.load_tools()
    found = []
    for c in calls:
        tool = tools.get(c.name)
        if tool is None:
            continue
        # Judge what will really run: an Enter you didn't ask for is dropped, so it needs no question.
        args = dictation.check_typing(c.name, c.args or {}, heard)[0]
        hit = guard.check_tool(tool, args, heard, seen) if outside else None
        if hit:
            log.info("Asking first (%s): %s", hit[0], c.name)
            found.append((c, hit[1]))
        elif tool.confirm and not _harmless(c):
            found.append((c, guard.email_question(c.args or {}) if c.name == "send_email" else ""))
    return found


def _harmless(call) -> bool:
    """A confirm: true tool call that can't change anything, so it doesn't need a yes."""
    if call.name == "run_command":
        from actions.knowledge import is_read_only

        if is_read_only(str((call.args or {}).get("command", ""))):
            log.info("Read-only command; running without asking.")
            return True
    return False


def _confirmation_question(calls, reply_hint: str, questions: list[str] | None = None) -> tuple[str, str]:
    """Return (spoken question, short summary for pending state).

    questions: what will really be done, worded by guard.py; used instead of the model's own
    description, which text it has read could have influenced.
    """
    for c in calls:
        print(f"Confirm? {c.name} {c.args or ''}", flush=True)
    detail = "; ".join(f"{c.name} {' '.join(map(str, c.args.values()))}".strip() for c in calls)
    status.notify(f"Waiting for your OK: {detail}")
    hud.pending(detail)
    if questions:
        exact = " Also: ".join(q.rstrip(".?") + "." for q in questions)
        return f"{exact} Shall I go ahead, sir?", f"{exact} ({detail})"
    summary = (reply_hint or f"This will run {detail}.").strip()
    if summary.endswith("?"):  # the model already asked ("Send that email to Ada, sir?")
        return summary, f"{summary} ({detail})"
    # "Closing X, sir." + "Shall I go ahead, sir?" doubled the "sir" and sounded already done.
    plain = re.sub(r"[,\s]*\bsir\b[.!]*$", "", summary, flags=re.I).rstrip(" .!")
    return f"{plain}. Shall I go ahead, sir?", f"{summary} ({detail})"


# Tools whose output is just "done that" (no information for the user): when they all
# succeed, the first reply is the whole answer. So is any tool (a skill, say) made only of
# actions like these, even though they now say what they did.
QUIET_TOOLS = frozenset({
    "open_app", "open_chrome", "open_website", "google_search", "open_modrinth", "open_cursor",
    "work_mode", "specific_monitor", "type_text", "copy_to_clipboard", "mouse", "click_ui_element",
    "click_on", "type_into", "media", "volume", "brightness", "window", "move_window",
    "close_window", "scroll", "press_hotkey", "lock_screen", "sleep_computer", "open_file",
    "set_reminder", "snooze_reminder", "price_alert", "cancel_reminder", "remember_fact",
    "forget_fact", "learn_name", "forget_name", "save_routine", "run_routine", "delete_routine",
    "start_dictation", "write_doc", "background_task", "stop_background_task", "background_browser_login",
})


QUIET_ACTIONS = QUIET_TOOLS | {"open_url", "open_url_on_monitor", "launch_app", "run_tools"}


def _quiet(call) -> bool:
    if call.name in QUIET_TOOLS:
        return True
    import config

    tool = config.load_tools().get(call.name)
    return bool(tool and tool.steps and all(name in QUIET_ACTIONS for name, _ in tool.steps))


def _call_key(call) -> tuple:
    args = getattr(call, "args", None) or {}
    norm = tuple(sorted((str(k), str(v).strip().lower()) for k, v in dict(args).items()))
    return call.name, norm


def _run_tool_loop(
    brain,
    heard: str,
    initial_calls: list,
    initial_reply: str,
    initial_end: bool,
    *,
    prior_rounds: list[tuple[list, list]] | None = None,
    confirmed_first: bool = False,
    ack: str = "",
    smart: bool = False,
) -> tuple[str, list, list, bool, PendingConfirmation | None]:
    """Run one or more chained tool rounds (up to MAX_TOOL_ROUNDS).

    Pauses and returns a PendingConfirmation if any round contains a confirm: true tool
    (unless confirmed_first=True for the first round, which was just approved).
    ack: what the user is hearing while this runs (so the answer doesn't repeat it).
    """
    rounds: list[tuple[list, list]] = list(prior_rounds or [])
    all_calls: list = [c for rc, _ in rounds for c in rc]
    all_results: list = [r for _, rr in rounds for r in rr]

    current_calls = list(initial_calls)
    current_reply = initial_reply
    current_end = initial_end
    first_round = True

    def ask(calls: list, questions: list[str]):
        """Pause before calls and wait for a yes."""
        question, summary = _confirmation_question(calls, current_reply, questions)
        brain.remember(heard, question, all_calls, all_results)
        pending = PendingConfirmation(heard=heard, calls=calls, summary=summary, prior_rounds=rounds)
        return question, all_calls + calls, all_results, False, pending

    while current_calls:
        if _corrected():  # you fixed the words these calls came from
            log.info("Words corrected; not running %s.", ", ".join(c.name for c in current_calls))
            if all_calls:
                brain.remember(heard, "I stopped there, sir.", all_calls, all_results)
            return "", all_calls, all_results, False, None
        approved = first_round and confirmed_first
        outside = guard.outside_read(getattr(brain, "history", []), all_calls)
        if not approved:
            asks = _to_confirm(current_calls, heard, outside, guard.seen_links(rounds))
            if asks:
                exact = [q for _, q in asks if q]
                # One without exact wording (your own confirm: true tool): name it as well.
                exact += [f"Run {c.name.replace('_', ' ')}" for c, q in asks if not q] if exact else []
                return ask(current_calls, exact)

        first_round = False
        if not ack:
            _working_chime()
        guard.begin(outside, approved)
        try:
            results = _run_calls(current_calls, heard)
        finally:
            blocked = guard.end()
        ran = len(results)  # fewer than asked for if a step was stopped
        rounds.append((current_calls[:ran], results))
        all_calls.extend(current_calls[:ran])
        all_results.extend(results)
        if blocked:  # only the click itself showed it needs a yes (it landed on "Send")
            import config
            from brain import Call

            name, args, question = blocked
            retry = Call(name, args) if name in config.load_tools() else current_calls[ran - 1]
            rest = current_calls[ran:]
            return ask([retry, *rest], [question, *(q for _, q in _to_confirm(rest, heard, True) if q)])

        # Fast path: single round of plain actions that all worked: the reply already said
        # it ("Moving Claude to monitor one, sir."), so no second Gemini call, no second line.
        if len(rounds) == 1 and all(
            r.ok and (not r.has_news or (_quiet(c) and not getattr(r, "speak_up", False)))
            for c, r in zip(current_calls, results)
        ):
            current_reply = current_reply or ack or "Done, sir."
            brain.remember(heard, current_reply, all_calls, all_results)
            return current_reply, all_calls, all_results, current_end, None

        status.set_state("thinking")
        allow_more = len(rounds) < MAX_TOOL_ROUNDS
        try:
            follow = brain.follow_up_turn(heard, rounds, allow_tools=allow_more, already_said=ack, smart=smart)
        except Exception:
            log.exception("Gemini follow-up request failed.")
            fallback = current_reply if all(r.ok for r in results) else FAILED_REPLY
            if fallback:
                brain.remember(heard, fallback, all_calls, all_results)
            return fallback, all_calls, all_results, current_end, None

        # A follow-up must not redo what already ran this turn (that re-moved windows and
        # re-asked "shall I?" for a close the user had just approved).
        done_keys = {_call_key(c) for c in all_calls}
        fresh = [c for c in (follow.calls or []) if _call_key(c) not in done_keys]
        if follow.calls and not fresh:
            log.info("Follow-up repeated calls that already ran; not running them again.")
        follow.calls = fresh
        if follow.calls and allow_more:
            log.info(
                "Chaining tool round %d/%d: %s",
                len(rounds) + 1,
                MAX_TOOL_ROUNDS,
                ", ".join(c.name for c in follow.calls),
            )
            current_calls = follow.calls
            current_reply = follow.reply
            current_end = follow.end
            continue

        final_reply = follow.reply or (current_reply if all(r.ok for r in results) else FAILED_REPLY)
        if final_reply:
            brain.remember(heard, final_reply, all_calls, all_results)
        return final_reply, all_calls, all_results, follow.end, None

    return current_reply, all_calls, all_results, current_end, None


EARLY_GRACE_S = 0.3  # the reply is ready but the answer isn't: wait this long before saying it


def _respond(src: _Source, brain, audio: np.ndarray | None, pending: PendingConfirmation | None, fix: Fix | None = None):
    """brain.respond, but say the reply as soon as it's written when the rest is still coming.

    The answer's tool calls (a page of document text, say) can take seconds longer than
    its one-line reply; saying the line meanwhile hides that wait. Returns
    (turn, handled, barged). handled is None when nothing was said early (go on as
    usual); otherwise it is _handle_turn's result plus the line said, as
    (reply, calls, results, end, pending, said): the tools started the moment the
    answer was complete, even mid-sentence. If you talked over the line, turn is None
    and barged is your audio; the turn still finishes in the background, like an ack
    you talked over.

    fix: words corrected on the panel, answered instead of a recording.
    """
    box: dict = {"heard": fix.said} if fix else {}
    answered = threading.Event()  # brain.respond returned (or failed)
    finished = threading.Event()  # ...and, if the reply was said early, its tools ran
    replied = threading.Event()
    lock = threading.Lock()

    def on_heard(said: str) -> None:
        box["heard"] = said
        hud.heard(said)  # show the words while the answer is worked out

    def on_reply(reply: str) -> None:
        box["reply"] = reply
        replied.set()

    def work() -> None:
        try:
            box["turn"] = brain.answer(fix.said, on_reply=on_reply, was=fix.was) if fix else brain.respond(
                audio, src.rate,
                pending_summary=pending.summary if pending else None,
                on_heard=on_heard,
                on_reply=on_reply if pending is None else None,  # a yes/no answer: decide first
            )
        except Exception as e:
            box["error"] = e
        with lock:
            answered.set()
            early = box.get("early", "")
        replied.set()
        if early and "turn" in box:
            try:
                box["handled"] = _handle_turn(brain, box["turn"], None, ack=early)
            except Exception:
                log.exception("Tool turn failed.")
                box["handled"] = (FAILED_REPLY, [], [], False, None)
            with lock:
                box["checked"] = True
                abandoned = box.get("abandoned", False)
            if abandoned:  # you talked over the line: log what was done, say nothing
                log_it()
        finished.set()

    def log_it() -> None:
        reply, calls, results, _, _ = box["handled"]
        memory.log_exchange(box["turn"].heard, reply, calls, results)

    threading.Thread(target=work, name="answer", daemon=True).start()
    replied.wait()
    early = ""
    if not answered.wait(EARLY_GRACE_S) and _may_say_early(brain, box.get("heard", ""), box.get("reply", "")):
        with lock:
            if not answered.is_set():
                early = box["early"] = box["reply"]
    if not early:
        answered.wait()
        if "error" in box:
            raise box["error"]
        return box["turn"], None, None

    log.info("Saying the reply while the rest of the answer is written.")
    print(f"You:    {box['heard']}", flush=True)
    print(f"{_name()}: {early}", flush=True)
    hud.reply(early)
    barged = _speak(src, early)
    if barged:
        with lock:
            box["abandoned"] = True
            checked = box.get("checked", False)
        if checked:  # the turn already finished: log it here
            log_it()
        return None, None, barged
    if not finished.is_set():
        status.set_state("thinking")
    finished.wait()
    if "error" in box:
        raise box["error"]
    return box["turn"], (*box["handled"], early), None


def _may_say_early(brain, heard: str, reply: str) -> bool:
    """Whether a reply can be said before the rest of its answer is known."""
    if not heard or not reply or _buttons.qsize():
        return False
    if _starts_dictation(heard):
        return False  # dictation replaces the reply
    prev = brain.last_exchange()
    if prev and _norm(reply) == _norm(prev[1]) and _norm(heard) != _norm(prev[0]):
        return False  # maybe a stale copy of the last answer (_drop_stale_reply)
    return True


def _rest(text: str, said: str) -> str:
    """What is left of text to say after the line already said."""
    if not said:
        return text
    t, s = (text or "").strip(), said.strip()
    if t == s:
        return ""
    plain = re.sub(r"[,\s]*\bsir\b[.!]*$", "", s, flags=re.I).rstrip(" .!")
    for head in (s, plain):  # "Closing X, sir." then "Closing X. Shall I go ahead, sir?"
        if head and t.startswith(head):
            return t[len(head):].lstrip(" .,!").strip()
    return t


def _speak(src: _Source, text: str, cache: bool = False, local: bool = False) -> list[np.ndarray] | None:
    """Say text while watching the mic.

    Returns None if it was said in full, the captured audio if you talked over
    it (barge-in), or [] if it was cut off another way (hotkey, or you fixed a word on the panel).
    """
    if _corrected():
        return []  # it answers the wrong words
    status.set_state("speaking")
    finished = [True]
    done = threading.Event()

    def run() -> None:
        try:
            finished[0] = tts.speak(text, cache=cache, local=local)
        finally:
            done.set()

    threading.Thread(target=run, name="speak", daemon=True).start()
    if not BARGE_IN:
        done.wait()
        return None if finished[0] else []
    recent: deque[np.ndarray] = deque(maxlen=max(1, int(BARGE_KEEP_S / 0.04)))
    echo: deque[float] = deque(maxlen=150)
    played_s = loud_s = 0.0
    while not done.is_set():
        b = src.read(0.1)
        if b is None:
            continue
        dur = len(b) / src.rate
        level = _rms(b)
        recent.append(b)
        if not tts.PLAYING.is_set():
            loud_s = 0.0  # between sentences the echo tail is unreliable; wait for audio
            continue
        played_s += dur
        if played_s < BARGE_WARMUP_S or not echo:
            echo.append(level)
            continue
        threshold = max(
            float(np.percentile(echo, 90)) * BARGE_ECHO_RATIO,
            _last_noise * SPEECH_START_RATIO * 1.5,
            BARGE_MIN_RMS,
        )
        if level >= threshold:
            loud_s += dur
        else:
            loud_s = max(0.0, loud_s - dur / 2)
            echo.append(level)
        if loud_s >= BARGE_MIN_S:
            log.info("Barge-in: you spoke over VIRA (level %.3f > %.3f).", level, threshold)
            tts.stop()
            done.wait(1.0)
            return list(recent)
    return None if finished[0] else []


def interrupt() -> bool:
    """Stop VIRA mid-sentence (hotkey). True if something was being said."""
    if tts.PLAYING.is_set():
        tts.stop()
        return True
    return False


def _resolve_confirm_decision(turn) -> str:
    """Classify the user's reply to a confirmation prompt: 'approve', 'cancel', or 'replace'."""
    decision = (getattr(turn, "confirm_decision", "") or "").lower().strip()
    if decision == "approve":
        # Never approve if the user explicitly said no/cancel/wait.
        if NO_RE.search(turn.heard):
            return "cancel"
        return "approve"
    if decision in ("cancel", "replace"):
        return decision
    # Fallback heuristic if the model omitted confirm_decision.
    if YES_RE.search(turn.heard) and not NO_RE.search(turn.heard) and not turn.calls:
        return "approve"
    if NO_RE.search(turn.heard) and not turn.calls:
        return "cancel"
    return "replace" if turn.calls else "cancel"


def _handle_turn(
    brain,
    turn,
    pending: PendingConfirmation | None,
    ack: str = "",
) -> tuple[str, list, list, bool, PendingConfirmation | None]:
    """Decide what to do with a heard turn. Returns (reply, calls, results, end, still_pending)."""
    if pending is not None:
        hud.clear_pending()
        decision = _resolve_confirm_decision(turn)
        if decision == "approve":
            log.info("Confirmed %s.", ", ".join(c.name for c in pending.calls))
            return _run_tool_loop(
                brain,
                pending.heard,
                pending.calls,
                turn.reply or "Done, sir.",
                turn.end,
                prior_rounds=pending.prior_rounds,
                confirmed_first=True,
                ack=ack,
            )
        if decision == "cancel":
            log.info("Cancelled %s.", ", ".join(c.name for c in pending.calls))
            reply = turn.reply or "Very well, sir. I'll leave it."
            brain.remember(turn.heard, reply)
            return reply, [], [], turn.end, None
        log.info("Confirmation replaced by new request; dropped %s.", ", ".join(c.name for c in pending.calls))
        # Fall through to handle the new request normally.

    if turn.calls:
        return _run_tool_loop(brain, turn.heard, turn.calls, turn.reply, turn.end, ack=ack, smart=turn.hard)

    if turn.hard and _corrected():
        return "", [], [], False, None

    if turn.hard:  # math, code, "explain this": the stronger model writes the answer
        try:
            deep = brain.think(turn.heard, already_said=ack)
        except Exception:
            log.exception("Hard-question request failed.")
            return FAILED_REPLY, [], [], turn.end, None
        return deep.reply or FAILED_REPLY, [], [], turn.end, None

    if pending is not None and turn.heard and turn.reply:
        # Replaced pending with a plain spoken answer (brain.respond skipped remember when pending was set).
        brain.remember(turn.heard, turn.reply)
    return turn.reply, [], [], turn.end, None


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", (text or "").lower()).strip()


def _drop_stale_reply(brain, turn) -> None:
    """Don't let a new command be acknowledged with the previous answer.

    The model sometimes copies its last line as the reply for a new tool call
    ("open math" -> "I couldn't find an open window for Antigravity, sir.").
    """
    if not turn.calls or not turn.reply:
        return
    prev = brain.last_exchange()
    if prev and _norm(turn.reply) == _norm(prev[1]) and _norm(turn.heard) != _norm(prev[0]):
        log.info("Reply repeated the previous answer; using a plain acknowledgement.")
        turn.reply = "Right away, sir."


def _handle_button(src, brain, btn: str, pending: PendingConfirmation | None):
    """Act on a panel button pressed while listening. Returns what is still pending."""
    hud.clear_pending()
    if pending is None:
        return None  # Stop with nothing waiting: the speech was already cut off
    names = ", ".join(c.name for c in pending.calls)
    if btn == "approve":
        log.info("Approved %s from the panel.", names)
        status.set_state("thinking")
        reply, calls, results, _, still = _run_tool_loop(
            brain, pending.heard, pending.calls, "Done, sir.", False,
            prior_rounds=pending.prior_rounds, confirmed_first=True,
        )
    else:
        log.info("Cancelled %s from the panel.", names)
        reply, calls, results, still = "Very well, sir. I'll leave it.", [], [], None
        brain.remember(pending.heard, reply)
    memory.log_exchange(f"({btn} button)", reply, calls, results)
    if reply:
        print(f"{_name()}: {reply}", flush=True)
        hud.reply(reply, brain.take_show())
        _speak(src, reply, cache=reply == "Very well, sir. I'll leave it.")
    return still


def _ack_for(brain, turn, pending: PendingConfirmation | None) -> str:
    """The line to say while tools run, or '' if this turn runs no tools right away.

    Speaking "Checking your calendar, sir." while the calendar loads (instead of
    after) hides the tool and follow-up time behind speech.
    """
    if pending is not None:
        decision = _resolve_confirm_decision(turn)
        if decision == "approve":
            return turn.reply
        if decision == "cancel":
            return ""
    if turn.calls and not _to_confirm(turn.calls, turn.heard, guard.outside_read(getattr(brain, "history", []), [])):
        return turn.reply
    if turn.hard and not turn.calls:
        return turn.reply  # "Let me work that out, sir." while the stronger model thinks
    return ""


def _handle_with_ack(src, brain, turn, pending, ack: str):
    """Run the turn's tools on a worker thread while saying ack.

    Returns (result of _handle_turn or None, barged audio). If you talk over the
    ack, the tools still finish in the background and are logged, but their
    answer isn't spoken: you've moved on.
    """
    box: dict = {}
    done = threading.Event()
    lock = threading.Lock()  # exactly one side logs an abandoned exchange

    def log_it() -> None:
        reply, calls, results, _, _ = box["result"]
        memory.log_exchange(turn.heard, reply, calls, results)

    def work() -> None:
        try:
            box["result"] = _handle_turn(brain, turn, pending, ack=ack)
        except Exception:
            log.exception("Tool turn failed.")
            box["result"] = (FAILED_REPLY, [], [], False, None)
        with lock:
            done.set()
            abandoned = box.get("abandoned", False)
        if abandoned:
            log_it()

    threading.Thread(target=work, name="tools", daemon=True).start()
    print(f"{_name()}: {ack}", flush=True)
    hud.reply(ack)
    # Starting dictation is dictation speech too: the Windows voice, no Gemini call.
    barged = _speak(src, ack, local=any(c.name == "start_dictation" for c in turn.calls))
    if barged:
        with lock:
            box["abandoned"] = True
            finished = done.is_set()
        if finished:
            log_it()
        return None, barged
    if not done.is_set():
        status.set_state("thinking")
        done.wait()
    return box["result"], None


_next_opts_lock = threading.Lock()
_next_opts: dict[str, bool] = {}


def set_next_trigger(*, skip_greeting: bool = False, check_continuation: bool = False) -> None:
    """Hint for the next converse() call (e.g. skip greeting on hotkey, or one-shot wake)."""
    with _next_opts_lock:
        _next_opts["skip_greeting"] = skip_greeting
        _next_opts["check_continuation"] = check_continuation


def _pop_next_trigger() -> tuple[bool, bool]:
    with _next_opts_lock:
        skip = _next_opts.pop("skip_greeting", False)
        cont = _next_opts.pop("check_continuation", False)
    return skip, cont


def converse(greeting: str | None = None, *, check_continuation: bool = False) -> None:
    """Hold a back-and-forth voice conversation until you go quiet or say goodbye.

    check_continuation=True peeks briefly after a wake phrase so one-shot commands
    like "wake up vira, pause the music" skip the greeting and capture seamlessly.
    """
    global BARGE_IN
    if not _busy.acquire(blocking=False):
        log.info("A conversation is already running.")
        return
    skip_greeting, queued_cont = _pop_next_trigger()
    if skip_greeting:
        greeting = None
    check_continuation = check_continuation or queued_cont
    src: _Source | None = None
    try:
        import config

        settings = config.load_settings()
        BARGE_IN = settings.barge_in
        import scheduler

        scheduler.start()  # no-op if vira.py already started it
        brain = _get_brain()
        src = _Source()
        screenwords.refresh()  # the first read is slower (loads the text reader)
        meter = _VoiceMeter(src.rate)
        barged: list[np.ndarray] | None = None
        if check_continuation:
            barged = _peek_continuation(src, meter)
        if greeting and not barged:
            barged = _speak(src, greeting, cache=True)
        pending: PendingConfirmation | None = None  # tool calls waiting for "yes"
        while _take_button():  # presses from before this conversation mean nothing now
            pass
        import learned

        learned.new_conversation()  # "save that as a routine" means this conversation's actions
        dictation.reset()
        dictating: dictation.Dictation | None = None  # typing what you say, word for word
        # Ends only when you say goodbye (or similar) or IDLE_TIMEOUT_S pass without
        # anything understandable. Noise, coughs and mumbles don't reset the clock.
        idle_deadline = time.monotonic() + IDLE_TIMEOUT_S
        beeped = False
        while True:
            fix = _take_fix()
            if fix:  # words you corrected on the panel: answer those instead of listening
                audio, pending = None, None
                hud.clear_pending()
                status.set_state("thinking")
                print(f"You:    {fix.said}  (corrected)", flush=True)
                hud.heard(fix.said)
                _learn_from(fix)
            elif barged:  # you're already talking: keep recording, no beep
                status.set_state("listening")
                audio = record_utterance(src, already=barged, meter=meter)
            else:
                src.flush()
                if not beeped:  # one "listening" beep per reply, not after every cough
                    _beep()
                    src.flush()  # drop the beep itself
                    beeped = True
                status.set_state("listening")
                log.info("Listening...")
                audio = record_utterance(src, meter=meter, deadline=idle_deadline)
            barged = None
            if not fix and (_editing.is_set() or not _fixes.empty()):
                hud.live("")
                idle_deadline = time.monotonic() + IDLE_TIMEOUT_S
                continue
            btn = _take_button()
            if btn and not fix:
                pending = _handle_button(src, brain, btn, pending)
                idle_deadline = time.monotonic() + IDLE_TIMEOUT_S
                beeped = False
                continue
            if not fix and (audio is None or (audio.size == 0 and time.monotonic() >= idle_deadline)):
                if pending:
                    log.info("No answer; not running %s.", ", ".join(c.name for c in pending.calls))
                log.info("Nothing said for %.0fs; ending conversation.", IDLE_TIMEOUT_S)
                _beep(520.0)
                return
            if not fix and audio.size == 0:
                hud.live("")  # it was only noise
                continue
            if dictating is not None:
                status.set_state("thinking")
                try:
                    said = fix.said if fix else brain.transcribe(audio, src.rate)
                except Exception:
                    log.exception("Transcription failed while dictating.")
                    said = ""
                if not said:
                    hud.live("")
                    beeped = True  # no beep after every pause while dictating
                    continue
                print(f"You:    {said}", flush=True)
                hud.heard(said)
                try:
                    if fix:
                        time.sleep(0.15)  # the keyboard is on its way back from the panel to your window
                        reply, finished = dictating.correct(fix.was, said)
                    else:
                        reply, finished = dictating.handle(said)
                except Exception:
                    log.exception("Dictation typing failed.")
                    reply, finished = "Sorry sir, I couldn't type that.", True
                if finished:
                    if dictating.text.strip():
                        brain.remember("(dictation)", f"Typed for you: {dictating.text.strip()}")
                        memory.log_exchange("(dictation)", reply, [], [])
                    dictating = None
                    log.info("Dictation finished.")
                else:
                    hud.action("Dictating: say 'done' to stop, 'send it' to send, 'scratch that' to erase")
                if reply:
                    print(f"{_name()}: {reply}", flush=True)
                    hud.reply(reply)
                    barged = _speak(src, reply, local=True)  # the Windows voice: no Gemini call
                idle_deadline = time.monotonic() + IDLE_TIMEOUT_S
                beeped = not finished  # quiet while dictating; the usual beep once it's over
                continue
            status.set_state("thinking")
            try:
                turn, handled, barged = _respond(src, brain, audio, pending, fix)
            except Exception:
                log.exception("Could not answer.")
                status.set_state("speaking")
                tts.speak(getattr(brain, "TROUBLE", "Sorry sir, I can't reach Gemini right now."), cache=True)
                return
            if turn is None:  # you talked over the early reply: listen to the new request
                pending = None
                idle_deadline = time.monotonic() + IDLE_TIMEOUT_S
                continue
            if handled is not None:  # the reply was said while the answer was still coming
                if turn.learned:
                    hud.action(turn.learned)
                reply, calls, results, _, pending, early = handled
                should_end = turn.end
                memory.log_exchange(turn.heard, reply, calls, results)
                show = brain.take_show()
                rest = _rest(reply, early)
                if _take_stop():
                    log.info("Stopped from the panel; not saying the answer.")
                    pending = None
                elif rest:
                    print(f"{_name()}: {rest}", flush=True)
                    hud.reply(reply, show)
                    barged = _speak(src, rest, cache=rest == FAILED_REPLY)
                elif show:
                    hud.reply(early, show)
                if dictation.take_request() is not None:
                    dictating = dictation.Dictation()
                    log.info("Dictation started.")
                    hud.action("Dictating: say 'done' to stop, 'send it' to send, 'scratch that' to erase")
                if dictating is None and pending is None and not barged and not _corrected() and (should_end or is_goodbye(turn.heard)):
                    log.info("Conversation ended.")
                    return
                idle_deadline = time.monotonic() + IDLE_TIMEOUT_S
                beeped = False
                continue
            if _corrected():  # fixed while the answer was being worked out: it was for the wrong words
                brain.take_show()
                continue
            if not turn.heard:
                hud.live("")  # it was only noise
                if time.monotonic() >= idle_deadline:
                    log.info("Nothing understandable for %.0fs; ending conversation.", IDLE_TIMEOUT_S)
                    _beep(520.0)
                    return
                continue  # noise: keep listening, same deadline
            print(f"You:    {turn.heard}", flush=True)
            hud.heard(turn.heard)
            if turn.learned:
                hud.action(turn.learned)
            if pending is None and not turn.calls and _starts_dictation(turn.heard):
                from brain import Call

                log.info("Dictation phrase: starting dictation.")
                turn.calls = [Call("start_dictation", {"target": ""})]
                turn.reply = "Ready, sir. Go ahead."
            if _take_stop():  # Stop pressed while Gemini was thinking
                log.info("Stopped from the panel; ignoring that turn.")
                brain.take_show()
                idle_deadline = time.monotonic() + IDLE_TIMEOUT_S
                beeped = False
                continue
            _drop_stale_reply(brain, turn)
            ack = _ack_for(brain, turn, pending)
            if ack:
                handled, barged = _handle_with_ack(src, brain, turn, pending, ack)
                if handled is None:  # you talked over the ack: listen to the new request
                    pending = None
                    idle_deadline = time.monotonic() + IDLE_TIMEOUT_S
                    continue
                reply, calls, results, _, pending = handled
                should_end = turn.end  # only your words end it, not a tool follow-up
                memory.log_exchange(turn.heard, reply, calls, results)
                show = brain.take_show()
                if _take_stop():
                    log.info("Stopped from the panel; not saying the answer.")
                    pending = None
                elif reply and reply.strip() != ack.strip():
                    print(f"{_name()}: {reply}", flush=True)
                    hud.reply(reply, show)
                    barged = _speak(src, reply, cache=reply == FAILED_REPLY)
                elif show:
                    hud.reply(ack, show)
            else:
                reply, calls, results, _, pending = _handle_turn(brain, turn, pending)
                should_end = turn.end  # only your words end it, not a tool follow-up
                reply = reply or ("Very good, sir." if should_end else "")
                memory.log_exchange(turn.heard, reply, calls, results)
                if reply:
                    print(f"{_name()}: {reply}", flush=True)
                    hud.reply(reply, brain.take_show())
                    barged = _speak(src, reply, cache=reply in ("Very good, sir.", FAILED_REPLY))
            if dictation.take_request() is not None:
                dictating = dictation.Dictation()
                log.info("Dictation started.")
                hud.action("Dictating: say 'done' to stop, 'send it' to send, 'scratch that' to erase")
            if dictating is None and pending is None and not barged and not _corrected() and (should_end or is_goodbye(turn.heard)):
                log.info("Conversation ended.")
                return
            idle_deadline = time.monotonic() + IDLE_TIMEOUT_S  # you spoke: the 30 s starts again
            beeped = False
    finally:
        status.set_state("idle")
        if src is not None:
            src.close()
        _busy.release()

