#!/usr/bin/env python3
"""
VIRA: a voice assistant. Say the wake phrase, press the hotkey, or double clap, then talk;
it hears you, works out what you want, and runs the matching action.

(The double-clap trigger listens for two loud transients within a short time window; its
timing is tuned by the constants below.)

Run:
  python -m pip install -r requirements.txt
  python vira.py                 # in this console (Ctrl+C to stop)
  python vira.py --background    # no window; keeps running after you close the console
  python vira.py --stop          # stop the running copy (force-closes it if it doesn't answer)
  python vira.py --restart       # stop the running copy and start a fresh one in the background
  python vira.py --startup on    # start in the background when you sign in (off to undo)
  Log: data/logs/vira.log. Only one copy runs at a time: starting VIRA replaces the old one.

Tuning (constants below):
  SAMPLE_RATE   — usually 44100 or 48000; match your device if needed.
  BLOCK_MS      — analysis window size; smaller = snappier, noisier.
  SPIKE_RATIO   — how many times louder than the noise floor counts as a clap;
                    raise if false triggers; lower if claps are missed.
  COOLDOWN_S    — minimum seconds between double-clap logs (debounce).
  MIN_DOUBLE_GAP_S / MAX_DOUBLE_GAP_S — allowed time between the two claps.
  RETRIGGER_RATIO — audio must fall below threshold * this before another hit counts.
  NOISE_FLOOR_ALPHA — closer to 1 = slower baseline adaptation to room noise.
  MIN_RMS       — ignore spikes below this absolute level (float audio ~ [-1, 1]).
"""

from __future__ import annotations

import require_python  # noqa: F401  (first: stops an old Python with a clear message)
import logging
import logging.handlers
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

import winutil  # first: makes the process DPI-aware so screen coordinates are real pixels
import numpy as np
import sounddevice as sd

import conversation
import config
import hotkey
import runner
import scheduler
import status
import tts
import winaudio
import gemini
import wake

# --- tuning knobs -----------------------------------------------------------
SAMPLE_RATE = 44100
BLOCK_MS = 40
CHANNELS = 1

SPIKE_RATIO = 7.0
COOLDOWN_S = 0.45
MIN_DOUBLE_GAP_S = 0.05
MAX_DOUBLE_GAP_S = 0.35
RETRIGGER_RATIO = 0.55
NOISE_FLOOR_ALPHA = 0.992
MIN_RMS = 0.012
QUIET_GATE_MULT = 2.2  # update noise floor only when below floor * this
# Startup mic probe: if default input RMS stays below this, scan for a louder device.
INPUT_PROBE_S = 0.5
# Only true digital silence counts as dead: a quiet room on a laptop mic array can read ~3e-5.
INPUT_SILENT_RMS = 1e-6
# Mic reconnect: no audio for this long = device gone / PC woke from sleep.
MIC_STALL_S = 3.0
MIC_CHECK_S = 2.0  # how often to check whether Windows' default mic/speakers changed
MIC_RETRY_S = 3  # wait between attempts when no mic can be opened

# Save fixed phrases as WAV under .cache/speech/; replay skips the API.
SPEECH_CACHE_ENABLED = True

gemini.load_env()
tts.CACHE_ENABLED = SPEECH_CACHE_ENABLED

HERE = Path(__file__).resolve().parent
LOG_FILE = HERE / "data" / "logs" / "vira.log"


def _setup_logging() -> None:
    """Console (when there is one) plus a rotating file, so background runs can be checked."""
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%Y-%m-%d %H:%M:%S")
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    if sys.stderr is not None:  # pythonw has no console
        console = logging.StreamHandler()
        console.setFormatter(fmt)
        root.addHandler(console)
    try:
        LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.handlers.RotatingFileHandler(LOG_FILE, maxBytes=1_000_000, backupCount=2, encoding="utf-8")
        fh.setFormatter(fmt)
        root.addHandler(fh)
    except OSError:
        pass


_setup_logging()
# Hide per-request chatter from the Gemini SDK and its HTTP client.
for _noisy in ("google_genai", "httpx"):
    logging.getLogger(_noisy).setLevel(logging.WARNING)
log = logging.getLogger("clap_listen")

_wake: wake.WakeListener | None = None  # set in main() when the wake phrase is on
_ready_msg = ""  # set in main() once it knows which ways to start are on


def ready_message(wake_phrase: str, hotkey_combo: str, clap: bool) -> str:
    """How to start talking, naming only the ways that are on."""
    ways = [f'say "{wake_phrase}"'] if wake_phrase else []
    if hotkey_combo:
        ways.append("press " + "+".join(k.strip().capitalize() for k in hotkey_combo.split("+")))
    if clap:
        ways.append("double clap")
    if not ways:
        return "Running, but there's no way to start talking: turn on hotkey, wake_phrases or clap_trigger in config.yaml."
    return "Ready: " + " or ".join(filter(None, [", ".join(ways[:-1]), ways[-1]])) + ", then talk."


def block_samples() -> int:
    n = int(SAMPLE_RATE * BLOCK_MS / 1000)
    return max(n, 1)


def rms_mono(block: np.ndarray) -> float:
    if block.ndim > 1:
        block = np.mean(block.astype(np.float64), axis=1)
    else:
        block = block.astype(np.float64)
    if block.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(block**2)))


def _input_devices() -> list[tuple[int, dict]]:
    return [
        (i, dev)
        for i, dev in enumerate(sd.query_devices())
        if dev["max_input_channels"] >= 1
    ]


def _resolve_input_device_index(spec: str) -> int:
    spec = spec.strip()
    if spec.isdigit():
        idx = int(spec)
        sd.query_devices(idx)
        return idx
    needle = spec.lower()
    for idx, dev in _input_devices():
        if needle in dev["name"].lower():
            return idx
    raise ValueError(f"No input device matches {spec!r}")


def _probe_input_max_rms(device: int, blocksize: int) -> float | None:
    try:
        with sd.InputStream(
            device=device,
            samplerate=SAMPLE_RATE,
            channels=CHANNELS,
            dtype="float32",
            blocksize=blocksize,
        ) as stream:
            peak = 0.0
            deadline = time.monotonic() + INPUT_PROBE_S
            while time.monotonic() < deadline:
                data, _ = stream.read(blocksize)
                peak = max(peak, rms_mono(data))
            return peak
    except sd.PortAudioError:
        return None


def _choose_input_device(blocksize: int, verbose: bool = True) -> int:
    if verbose:
        log.info("Audio devices:\n%s", sd.query_devices())

    override = (os.environ.get("VIRA_INPUT_DEVICE") or "").strip()
    if override:
        try:
            idx = _resolve_input_device_index(override)
        except ValueError as e:
            log.error("%s", e)
            log.error("Set VIRA_INPUT_DEVICE to a device index or name substring.")
            raise SystemExit(1) from e
        name = sd.query_devices(idx)["name"]
        peak = _probe_input_max_rms(idx, blocksize)
        log.info("Using VIRA_INPUT_DEVICE [%d]: %s", idx, name)
        if peak is None:
            log.warning("Could not open configured mic; trying anyway.")
        elif peak < INPUT_SILENT_RMS:
            log.warning(
                "Configured mic looks silent (probe rms=%.5f). "
                "Check Windows input level or try another VIRA_INPUT_DEVICE.",
                peak,
            )
        else:
            log.info("Mic probe OK (rms=%.5f).", peak)
        return idx

    default = sd.default.device[0]
    if default is not None and default >= 0:
        default_name = sd.query_devices(default)["name"]
        peak = _probe_input_max_rms(default, blocksize)
        if peak is not None and peak >= INPUT_SILENT_RMS:
            log.info(
                "Using default microphone [%d]: %s (probe rms=%.5f)",
                default,
                default_name,
                peak,
            )
            return default
        log.warning(
            "Default mic [%d] %s is silent or unavailable (probe rms=%s); "
            "scanning other inputs...",
            default,
            default_name,
            f"{peak:.5f}" if peak is not None else "unopenable",
        )

    best_idx: int | None = None
    best_peak = -1.0
    for idx, dev in _input_devices():
        if default is not None and idx == default:
            continue
        peak = _probe_input_max_rms(idx, blocksize)
        if peak is not None and peak > best_peak:
            best_peak = peak
            best_idx = idx

    if best_idx is not None and best_peak >= INPUT_SILENT_RMS:
        log.info(
            "Auto-selected microphone [%d]: %s (probe rms=%.5f)",
            best_idx,
            sd.query_devices(best_idx)["name"],
            best_peak,
        )
        return best_idx

    if default is not None and default >= 0:
        log.warning("No active mic found; falling back to default [%d].", default)
        return default
    inputs = _input_devices()
    if not inputs:
        log.error("No input devices found.")
        raise SystemExit(1)
    idx, dev = inputs[0]
    log.warning("No active mic found; falling back to [%d] %s.", idx, dev["name"])
    return idx


def _reopen_audio(blocksize: int) -> int:
    """Restart PortAudio so it sees devices plugged in since launch, then pick a mic.

    This also moves VIRA's voice to the current default speakers/headphones.
    """
    deadline = time.monotonic() + 10
    while tts.PLAYING.is_set() and time.monotonic() < deadline:
        time.sleep(0.1)  # don't pull the device out from under a sentence
    try:
        sd._terminate()
        sd._initialize()
    except Exception as e:
        log.warning("Audio restart failed: %s", e)
    return _choose_input_device(blocksize, verbose=False)


# --- background running: one copy at a time, stoppable with --stop -------------
_INSTANCE_MUTEX = "Local\\ViraAssistantInstance"
_STOP_EVENT = "Local\\ViraAssistantStop"
_instance_handle = None


def _acquire_instance() -> bool:
    """False if another VIRA is already running."""
    global _instance_handle
    if sys.platform != "win32":
        return True
    import ctypes

    k32 = ctypes.windll.kernel32
    k32.CreateMutexW.restype = ctypes.c_void_p
    handle = k32.CreateMutexW(None, False, _INSTANCE_MUTEX)
    if k32.GetLastError() == 183:  # ERROR_ALREADY_EXISTS
        # Don't keep the handle: holding it would keep the mutex alive after the old copy exits.
        if handle:
            k32.CloseHandle(ctypes.c_void_p(handle))
        return False
    _instance_handle = handle
    return True


def _is_running() -> bool:
    """Is some VIRA holding the instance mutex? (Doesn't create it.)"""
    if sys.platform != "win32":
        return False
    import ctypes

    k32 = ctypes.windll.kernel32
    k32.OpenMutexW.restype = ctypes.c_void_p
    h = k32.OpenMutexW(0x00100000, False, _INSTANCE_MUTEX)  # SYNCHRONIZE
    if h:
        k32.CloseHandle(ctypes.c_void_p(h))
        return True
    return False


def _other_vira_pids() -> list[int]:
    """PIDs of other python processes running vira.py (not this one, not its launcher)."""
    if sys.platform != "win32":
        return []
    me = {os.getpid(), os.getppid()}
    ps = (
        "Get-CimInstance Win32_Process -Filter \"Name like 'python%'\" | "
        "Where-Object { $_.CommandLine -match '\\bvira\\.py' } | "
        "ForEach-Object { \"$($_.ProcessId)`t$($_.CommandLine)\" }"
    )
    try:
        out = subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps],
            capture_output=True, text=True, timeout=20, creationflags=0x08000000,  # no window
        ).stdout
    except Exception:  # noqa: BLE001
        return []
    pids = []
    for line in out.splitlines():
        pid, _, cmd = line.partition("\t")
        if not pid.strip().isdigit() or int(pid) in me:
            continue
        if any(flag in cmd for flag in ("--stop", "--help", "--startup")):
            continue  # a helper command, not a running VIRA
        pids.append(int(pid))
    return pids


def _stop_running(wait_s: float = 8.0, quiet: bool = False) -> bool:
    """Stop the running VIRA: ask nicely, then force-close it if it doesn't go. True if one was stopped."""
    say = (lambda m: None) if quiet else print
    asked = _signal_stop()
    if asked:
        end = time.monotonic() + wait_s
        while time.monotonic() < end and _is_running():
            time.sleep(0.2)
    leftovers = _other_vira_pids()
    if leftovers:
        # an older/stuck copy that didn't answer (or one from before --stop existed)
        for pid in leftovers:
            subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True,
                           creationflags=0x08000000)
        say(f"Force-closed {len(leftovers)} {config.assistant_name()} process(es) that didn't stop.")
        end = time.monotonic() + 5
        while time.monotonic() < end and _is_running():
            time.sleep(0.2)
    stopped = asked or bool(leftovers)
    if stopped:
        say(f"Stopped the previous {config.assistant_name()}.")
    return stopped


def _release_instance() -> None:
    global _instance_handle
    if _instance_handle and sys.platform == "win32":
        import ctypes

        ctypes.windll.kernel32.CloseHandle(ctypes.c_void_p(_instance_handle))
    _instance_handle = None


def _watch_stop_request(stop_event: threading.Event) -> None:
    """Set stop_event when `python vira.py --stop` signals us."""
    if sys.platform != "win32":
        return
    import ctypes

    k32 = ctypes.windll.kernel32
    k32.CreateEventW.restype = ctypes.c_void_p
    handle = k32.CreateEventW(None, True, False, _STOP_EVENT)
    if not handle:
        return
    k32.ResetEvent(ctypes.c_void_p(handle))  # a stop meant for the copy we replaced isn't for us

    def wait() -> None:
        k32.WaitForSingleObject(ctypes.c_void_p(handle), 0xFFFFFFFF)
        log.info("Stop requested.")
        stop_event.set()

    threading.Thread(target=wait, name="stop-watch", daemon=True).start()


def _signal_stop() -> bool:
    """Set the stop event a running VIRA waits on. False if none is listening."""
    if sys.platform != "win32":
        return False
    import ctypes

    k32 = ctypes.windll.kernel32
    k32.OpenEventW.restype = ctypes.c_void_p
    handle = k32.OpenEventW(0x0002, False, _STOP_EVENT)  # EVENT_MODIFY_STATE
    if not handle:
        return False
    k32.SetEvent(ctypes.c_void_p(handle))
    k32.CloseHandle(ctypes.c_void_p(handle))
    return True


def _request_stop() -> int:
    if not _stop_running():
        print(f"{config.assistant_name()} isn't running.")
    return 0


def _pythonw() -> str:
    exe = Path(sys.executable)
    w = exe.with_name("pythonw.exe")
    return str(w if w.is_file() else exe)


def _start_background() -> int:
    gemini.offer_key()  # here, while there is still a window to answer in
    if _is_running() or _other_vira_pids():
        _stop_running()  # replace the old copy instead of refusing to start
    flags = 0x00000008 | 0x00000200  # DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP
    subprocess.Popen(
        [_pythonw(), str(HERE / "vira.py")],
        cwd=str(HERE),
        creationflags=flags,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        close_fds=True,
    )
    print(f"{config.assistant_name()} is running in the background. Log: {LOG_FILE}\nStop it with: python vira.py --stop")
    return 0


def _set_startup(on: bool) -> int:
    import winreg

    key_path = r"Software\Microsoft\Windows\CurrentVersion\Run"
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, key_path, 0, winreg.KEY_SET_VALUE) as key:
        if on:
            cmd = f'"{_pythonw()}" "{HERE / "vira.py"}"'
            winreg.SetValueEx(key, "VIRA", 0, winreg.REG_SZ, cmd)
            print(f"{config.assistant_name()} will start in the background when you sign in:\n  {cmd}")
        else:
            try:
                winreg.DeleteValue(key, "VIRA")
            except FileNotFoundError:
                pass
            print(f"{config.assistant_name()} won't start at sign-in any more.")
    return 0


def on_double_clap(busy: threading.Event, trigger: str = "clap") -> None:
    """Run outside the mic loop so sleeps do not stall capture.

    Runs config.yaml's on_clap (re-read each time, so edits apply live). The mic is
    lent to the conversation module for the duration, and clap detection
    resumes when the sequence finishes.
    """
    if trigger != "wake":
        conversation.TAP.drain()
    conversation.TAP.active.set()
    try:
        if not config.DEFAULT_CONFIG.is_file():
            log.error("No config.yaml found next to vira.py; nothing to run.")
            return
        settings = config.load_settings()
        skip_greeting = trigger == "hotkey" and not settings.hotkey_greeting
        conversation.set_next_trigger(
            skip_greeting=skip_greeting,
            check_continuation=(trigger == "wake"),
        )
        runner.run_config()
    except Exception:
        log.exception("Double-clap sequence failed.")
    finally:
        conversation.TAP.active.clear()
        conversation.TAP.drain()
        if _wake is not None:
            _wake.reset()  # drop anything said before/while it ran
        busy.clear()
        log.info(_ready_msg)


def main() -> int:
    global _wake
    if not _acquire_instance():
        log.info("Another copy is running; stopping it and taking over.")
        _stop_running(quiet=True)
        if not _acquire_instance():
            log.error("The previous copy wouldn't stop; run: python vira.py --stop")
            return 1
    blocksize = block_samples()
    noise_floor = 1e-4
    floor_seeded = False
    last_logged_double = 0.0
    first_clap_time: float | None = None
    spike_armed = True
    clap_busy = threading.Event()  # set while a clap sequence/conversation runs
    trigger_lock = threading.Lock()  # clap and wake phrase can fire from different threads
    conversation.TAP.sample_rate = SAMPLE_RATE
    defaults = config.Config(on_clap=[], tools={})
    wake_phrases, wake_name, wake_sounds = defaults.wake_phrases, defaults.name, defaults.name_sounds_like
    hotkey_combo = config.DEFAULT_HOTKEY

    def start_sequence(reason: str, trigger: str = "clap") -> None:
        """Run on_clap unless something is already running."""
        with trigger_lock:
            if clap_busy.is_set() or conversation.TAP.active.is_set():
                return
            clap_busy.set()
            if trigger == "wake":
                # Capture audio right away so one-shot commands ("wake up vira, ...") aren't clipped.
                conversation.TAP.drain()
                conversation.TAP.active.set()
        log.info("%s detected.", reason[0].upper() + reason[1:])
        threading.Thread(target=on_double_clap, args=(clap_busy, trigger), daemon=True).start()

    log.info(
        "Listening (double clap: %.2f–%.2fs apart, rate=%d, block=%d ms, "
        "spike_ratio=%.1f, cooldown=%.2fs). Ctrl+C to stop.",
        MIN_DOUBLE_GAP_S,
        MAX_DOUBLE_GAP_S,
        SAMPLE_RATE,
        BLOCK_MS,
        SPIKE_RATIO,
        COOLDOWN_S,
    )
    if config.DEFAULT_CONFIG.is_file():
        try:
            cfg = config.load_config()
            log.info(
                "config.yaml: %d on_clap step(s): %s",
                len(cfg.on_clap),
                ", ".join(name for name, _ in cfg.on_clap),
            )
            wake_phrases, wake_name, wake_sounds = cfg.wake_phrases, cfg.name, cfg.name_sounds_like
            hotkey_combo = cfg.hotkey
        except config.ConfigError as e:
            log.error("config.yaml problem (fix before clapping): %s", e)

    # Offer to add a Gemini key now (main thread, before the mic starts) rather than mid-conversation.
    gemini.offer_key()
    if gemini.api_key():
        tts_model, voice, _ = tts.voice_config()
        log.info(
            "Gemini: brain=%s, voice=%s (%s)",
            gemini.env("GEMINI_CHAT_MODEL", gemini.CHAT_MODEL),
            voice,
            tts_model,
        )
    else:
        import hearing

        if not hearing.installed():
            log.error(f"{wake_name} can't hear yet. Run 'python setup_whisper.py' (recommended), or add a Gemini key to .env.")
            _release_instance()
            return 1
        log.info("No Gemini key: built-in commands only. A free key adds questions, screen reading and "
                 "multi-step jobs: https://aistudio.google.com/apikey")

    input_idx = _choose_input_device(blocksize)

    listener = wake.WakeListener(
        wake_phrases,
        on_wake=lambda phrase: start_sequence(f'wake phrase "{phrase}"', trigger="wake"),
        input_rate=SAMPLE_RATE,
        name=wake_name,
        sounds_like=wake_sounds,
    )
    if listener.start():
        _wake = listener

    def on_hotkey() -> None:
        """Talk hotkey: cut VIRA off if it's speaking, otherwise start talking."""
        from actions import computer

        if computer.abort():
            log.info("Hotkey: stopping the computer task.")
            return
        if conversation.interrupt():
            log.info("Hotkey: stopped speaking.")
            return
        start_sequence("hotkey", trigger="hotkey")

    def announce(text: str) -> None:
        """Speak a reminder/alert once nothing else is using the mic or speakers."""
        while True:
            with trigger_lock:
                if not clap_busy.is_set() and not conversation.TAP.active.is_set():
                    clap_busy.set()  # also keeps our own voice from counting as claps
                    break
            time.sleep(0.5)
        try:
            status.set_state("speaking")
            tts.speak(text, cache=False)
        finally:
            status.set_state("idle")
            if _wake is not None:
                _wake.reset()
            clap_busy.clear()

    hotkey_on = hotkey.start(hotkey_combo, on_hotkey)
    from actions.builtin import prewarm_start_apps

    prewarm_start_apps()
    settings = config.load_settings() if config.DEFAULT_CONFIG.is_file() else None
    if settings is None or not gemini.api_key() or "whisper" in (settings.hearing, settings.dictation_hearing):
        import hearing

        hearing.start()  # loads whisper's model in the background (~1-6 s); Gemini hears until then

        def warm_spelling() -> None:
            try:
                import spelling

                spelling.fix("warm up")  # loads the word list now (~0.5 s), not on the first command
            except Exception:
                log.debug("Spelling warm-up failed.", exc_info=True)

        threading.Thread(target=warm_spelling, name="spelling-warm", daemon=True).start()
    scheduler.start(announce=announce)
    import hud

    hud.start()  # the on-screen panel (config.yaml: hud)

    stop_event = threading.Event()
    _watch_stop_request(stop_event)
    clap_on = [True]

    def update_ready_message() -> None:
        global _ready_msg
        _ready_msg = ready_message(listener.phrases[0] if _wake else "", hotkey_combo if hotkey_on else "", clap_on[0])

    def refresh_settings() -> None:
        """Re-read clap_trigger every few seconds so config.yaml edits apply without a restart."""
        while not stop_event.wait(3.0):
            try:
                on = config.load_settings().clap_trigger if config.DEFAULT_CONFIG.is_file() else True
            except Exception:
                on = True
            changed = on != clap_on[0]
            clap_on[0] = on
            if changed:
                update_ready_message()
                log.info("Double clap %s.", "on" if on else "off (clap_trigger: false)")

    if config.DEFAULT_CONFIG.is_file():
        clap_on[0] = config.load_settings().clap_trigger
        if not clap_on[0]:
            log.info("Double clap off (clap_trigger: false in config.yaml).")
    update_ready_message()
    threading.Thread(target=refresh_settings, name="settings", daemon=True).start()
    said_ready = False

    # The mic is read through a callback into this queue. If no audio arrives for
    # MIC_STALL_S (device unplugged, Bluetooth switched, PC woke from sleep) or the
    # Windows default mic changes, the stream is reopened on the current device.
    blocks: queue.Queue[np.ndarray] = queue.Queue(maxsize=200)
    pinned_mic = bool((os.environ.get("VIRA_INPUT_DEVICE") or "").strip())

    def on_audio(indata, _frames, _time, flags) -> None:
        if flags.input_overflow:
            log.debug("Input overflow")
        try:
            blocks.put_nowait(indata.copy())
        except queue.Full:
            pass

    try:
        while not stop_event.is_set():
            mic_id = None if pinned_mic else winaudio.default_mic_id()
            spk_id = winaudio.default_speaker_id()
            next_check = time.monotonic() + MIC_CHECK_S
            try:
                stream = sd.InputStream(
                    device=input_idx,
                    samplerate=SAMPLE_RATE,
                    channels=CHANNELS,
                    dtype="float32",
                    blocksize=blocksize,
                    callback=on_audio,
                )
                stream.start()
                if not said_ready:
                    log.info(_ready_msg)
                    said_ready = True
            except sd.PortAudioError as e:
                log.error("Could not open the microphone: %s. Retrying in %ds.", e, MIC_RETRY_S)
                if stop_event.wait(MIC_RETRY_S):
                    break
                input_idx = _reopen_audio(blocksize)
                continue
            reason = ""
            try:
                while not stop_event.is_set():
                    try:
                        data = blocks.get(timeout=MIC_STALL_S)
                    except queue.Empty:
                        reason = f"no audio for {MIC_STALL_S:.0f}s"
                        break
                    if time.monotonic() >= next_check:
                        next_check = time.monotonic() + MIC_CHECK_S
                        now_mic = None if pinned_mic else winaudio.default_mic_id()
                        now_spk = winaudio.default_speaker_id()
                        if now_mic and mic_id and now_mic != mic_id:
                            reason = "the default microphone changed"
                            break
                        if now_spk and spk_id and now_spk != spk_id and not tts.PLAYING.is_set():
                            reason = "the default speakers changed"
                            break

                    # While a conversation is running, the mic belongs to it:
                    # hand over the audio and skip clap detection (speech/TTS would false-trigger).
                    if conversation.TAP.active.is_set():
                        conversation.TAP.push(data)
                        first_clap_time = None
                        continue
                    if clap_busy.is_set():
                        continue
                    if _wake is not None:
                        _wake.feed(data)
                    if not clap_on[0]:
                        first_clap_time = None
                        continue

                    level = rms_mono(data)

                    if not floor_seeded:
                        # Seed from real input; a fixed 1e-4 start can never adapt
                        # upward because the quiet gate would stay below room noise.
                        noise_floor = max(level, 1e-7)
                        floor_seeded = True

                    quiet_gate = noise_floor * QUIET_GATE_MULT
                    if level < quiet_gate:
                        noise_floor = NOISE_FLOOR_ALPHA * noise_floor + (
                            1.0 - NOISE_FLOOR_ALPHA
                        ) * level
                        noise_floor = max(noise_floor, 1e-7)

                    threshold = max(noise_floor * SPIKE_RATIO, MIN_RMS)
                    now = time.monotonic()
                    retrigger_level = threshold * RETRIGGER_RATIO

                    if level < retrigger_level:
                        spike_armed = True

                    if (
                        spike_armed
                        and level >= threshold
                        and (now - last_logged_double) >= COOLDOWN_S
                    ):
                        spike_armed = False
                        if first_clap_time is None:
                            first_clap_time = now
                        else:
                            gap = now - first_clap_time
                            if gap > MAX_DOUBLE_GAP_S:
                                first_clap_time = now
                            elif gap >= MIN_DOUBLE_GAP_S:  # sooner is one clap's echo: ignore it
                                first_clap_time = None
                                last_logged_double = now
                                log.debug(
                                    "Double clap: gap=%.3fs, rms=%.5f, noise_floor=%.5f, "
                                    "threshold=%.5f",
                                    gap,
                                    level,
                                    noise_floor,
                                    threshold,
                                )
                                start_sequence("double clap")
            finally:
                try:
                    stream.abort()
                    stream.close()
                except Exception:
                    pass
            if stop_event.is_set():
                break
            log.warning("Audio device change (%s); reconnecting...", reason)
            input_idx = _reopen_audio(blocksize)
            floor_seeded = False
            while not blocks.empty():
                blocks.get_nowait()
            if not stop_event.is_set():
                log.info("Audio reconnected.")
        log.info("Stopped.")
    except KeyboardInterrupt:
        log.info("Stopped.")
        return 0
    finally:
        _release_instance()

    return 0


if __name__ == "__main__":
    args = sys.argv[1:]
    if "--help" in args or "-h" in args:
        print(__doc__.split("Tuning")[0].strip())
        sys.exit(0)
    if "--stop" in args:
        sys.exit(_request_stop())
    if "--background" in args or "--restart" in args:
        sys.exit(_start_background())
    if "--startup" in args:
        i = args.index("--startup")
        choice = args[i + 1].lower() if i + 1 < len(args) else "on"
        sys.exit(_set_startup(choice not in ("off", "no", "false", "0")))
    sys.exit(main())