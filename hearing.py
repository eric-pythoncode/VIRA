"""Hearing on this PC: whisper.cpp's server turns a recording into words, Gemini is the backup.

brain.py asks here first (config.yaml: hearing / dictation_hearing). transcribe() returns the
words, '' if nothing was said, or None when whisper can't answer right now (not installed, still
loading, crashed, too slow); then brain.py asks Gemini instead, so a turn never waits on it.

whisper-server.exe runs as a hidden child process on 127.0.0.1 with the model loaded, so each
request is ~0.1-0.3 s on the GPU. It is tied to VIRA with a Windows job object: if VIRA
exits or is killed, Windows closes the server too, so it never keeps holding GPU memory.

Files (all under .cache/whisper/, which git ignores; VIRA_WHISPER_DIR moves it), downloaded
and checked by setup_whisper.py:
    cuda/Release/whisper-server.exe   NVIDIA build (tried first)
    cpu/Release/whisper-server.exe    used if the NVIDIA one won't start
    models/ggml-small.en.bin          used on the GPU
    models/ggml-base.en.bin           used on the CPU, or if small.en is missing
                                      (VIRA_WHISPER_MODEL picks another file for both)

Choices from testing (see hearing_test.py to check them with your own voice):
- small.en on the GPU: on 28 hard clips (fast speech, noise) it got 19 right, base.en 10,
  medium.en 18 and Gemini 21, at ~0.25 s. large-v3-turbo took ~1 s and was poor with noise.
- No --vad: whisper's voice detector clipped short words ("end" -> "and", "stop" -> "job").
- No names prompt: passing vocabulary made it invent words. The brain fixes misheard names.
- Without --vad, whisper makes things up for noise: "(buzzing)", "you", "Thank you." Those are
  filtered below.
"""

from __future__ import annotations

import atexit
import ctypes
import io
import json
import logging
import os
import re
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
import uuid
import wave
from pathlib import Path

import numpy as np

log = logging.getLogger("vira.hearing")

HERE = Path(__file__).resolve().parent
WHISPER_DIR = Path(os.environ.get("VIRA_WHISPER_DIR") or HERE / ".cache" / "whisper")
MODEL = os.environ.get("VIRA_WHISPER_MODEL") or ""  # "" = the best one for the build, below
MODELS = {"cuda": "ggml-small.en.bin", "cpu": "ggml-base.en.bin"}  # small.en is too slow on a CPU
BUILDS = ("cuda", "cpu")  # tried in this order
LOAD_TIMEOUT_S = 40.0  # model load; ~1-6 s on the GPU
REQUEST_TIMEOUT_S = 2.5  # slower than this and Gemini (~1.1 s) would have been quicker
MAX_FAILURES = 3  # in a row, then the server is restarted
QUIET_PEAK = 0.02  # loudest 0.2 s below this (RMS, 0..1) = no real speech

# Sounds whisper writes for noise: [BLANK_AUDIO], (buzzing), *music*, ♪
_TAGS = re.compile(r"\[[^\]]*\]|\([^)]*\)|\*[^*]*\*|[♪♫]+")
# Phrases whisper invents for silence or noise (learned from YouTube captions).
_NEVER_ALONE = {"you", "uh", "um", "hmm", "mm"}
_INVENTED_WHEN_QUIET = {"thank you", "thanks for watching", "thank you for watching", "bye", "so"}

_lock = threading.Lock()
_server: "_Server | None" = None
_failures = 0
_said_missing = False


def model_path(build: str = "cuda") -> Path:
    """The model file for a build; base.en stands in if the GPU's model isn't downloaded."""
    if MODEL:
        p = Path(MODEL)
        return p if p.is_absolute() else WHISPER_DIR / "models" / MODEL
    p = WHISPER_DIR / "models" / MODELS[build]
    base = WHISPER_DIR / "models" / MODELS["cpu"]
    return base if not p.is_file() and base.is_file() else p


def installed() -> bool:
    """True if a whisper-server build and the model are on disk."""
    return any(_exe(b).is_file() and model_path(b).is_file() for b in BUILDS)


def _exe(build: str) -> Path:
    return WHISPER_DIR / build / "Release" / "whisper-server.exe"


def status() -> str:
    """One line for logs and the startup message."""
    if not installed():
        return f"whisper not installed (expected {_exe('cuda')} and {model_path()})"
    s = _server
    if s is None:
        return "whisper not started"
    if s.ready.is_set():
        return f"whisper ready ({s.build}, {model_path(s.build).name})"
    return "whisper failed to start" if s.dead else "whisper loading"


def start() -> None:
    """Load the model in the background so the first command doesn't wait. Safe to call again."""
    global _server
    with _lock:
        if _server is not None and not _server.dead:
            return
        if not installed():
            global _said_missing
            if not _said_missing:
                _said_missing = True
                log.info("Hearing: %s; using Gemini. Run 'python setup_whisper.py' to install it.", status())
            return
        _server = _Server()
    threading.Thread(target=_server.run, name="whisper-start", daemon=True).start()


def stop() -> None:
    global _server
    with _lock:
        s, _server = _server, None
    if s is not None:
        s.stop()


def wait_ready(timeout: float = LOAD_TIMEOUT_S) -> bool:
    """Wait for the model to finish loading. False if whisper isn't installed or won't start."""
    end = time.monotonic() + timeout
    while (s := _server) is not None and not s.dead and time.monotonic() < end:
        if s.ready.wait(0.1):
            return True
    return False


def transcribe(wav: bytes, timeout: float = REQUEST_TIMEOUT_S) -> str | None:
    """The words in a 16-bit mono WAV, '' for no speech, or None if whisper can't answer now."""
    global _failures
    s = _server
    if s is None or s.dead:
        start()  # (re)start for next time; this turn goes to Gemini
        return None
    if not s.ready.is_set():
        return None
    t0 = time.monotonic()
    try:
        raw = s.post(wav, timeout)
    except Exception as e:
        _failures += 1
        log.warning("whisper didn't answer (%s); Gemini will hear this one.", str(e)[:120])
        if _failures >= MAX_FAILURES or s.proc.poll() is not None:
            log.warning("Restarting whisper after %d failure(s).", _failures)
            _failures = 0
            stop()
            start()
        return None
    _failures = 0
    said = clean(raw, loud=_loud(wav))
    log.info("whisper heard %r in %.2fs%s", said, time.monotonic() - t0, "" if said == raw.strip() else f" (raw {raw!r})")
    return said


def live(wav: bytes) -> str:
    """The words so far, for the panel to show while you talk ('' if there are none yet).

    Only on the GPU build: on the CPU each try takes ~1-2 s and would hold up the real one.
    A failure here means nothing: the finished recording still goes through transcribe().
    """
    s = _server
    if s is None or s.dead or not s.ready.is_set() or s.build != "cuda":
        return ""
    try:
        return clean(s.post(wav, REQUEST_TIMEOUT_S), loud=_loud(wav))
    except Exception as e:
        log.debug("Live words skipped: %s", e)
        return ""


def clean(text: str, loud: bool = True) -> str:
    """Drop the noise tags and phrases whisper invents when nobody spoke."""
    t = " ".join(_TAGS.sub(" ", text).split())
    bare = " ".join(re.findall(r"[a-z']+", t.lower()))
    if not bare or bare in _NEVER_ALONE:
        return ""
    if not loud and bare in _INVENTED_WHEN_QUIET:
        return ""
    return t


def _loud(wav: bytes) -> bool:
    """True if some 0.2 s of the recording is clearly louder than background noise."""
    try:
        with wave.open(io.BytesIO(wav)) as wf:
            rate = wf.getframerate()
            pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
    except Exception:
        return True
    win = max(1, int(rate * 0.2))
    if pcm.size < win:
        return float(np.sqrt(np.mean(pcm**2))) >= QUIET_PEAK if pcm.size else False
    n = pcm.size // win
    rms = np.sqrt(np.mean(pcm[: n * win].reshape(n, win) ** 2, axis=1))
    return float(rms.max()) >= QUIET_PEAK


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class _Server:
    def __init__(self) -> None:
        self.ready = threading.Event()
        self.dead = False
        self.build = ""
        self.port = 0
        self.proc: subprocess.Popen | None = None
        self._job = None

    def run(self) -> None:
        for build in BUILDS:
            if not (_exe(build).is_file() and model_path(build).is_file()):
                continue
            if self.dead:  # stop() was called while the last build was loading
                return
            t0 = time.monotonic()
            if self._launch(build):
                if self.dead:
                    self._kill()
                    return
                self.build = build
                self.ready.set()
                log.info("Hearing: whisper ready on %s in %.1fs (%s).", build, time.monotonic() - t0, model_path(build).name)
                return
            if self.dead:
                return
            log.warning("whisper %s build didn't start; see %s", build, WHISPER_DIR / "server.log")
        self.dead = True
        log.warning("Hearing: whisper couldn't start; using Gemini.")

    def _launch(self, build: str) -> bool:
        self.port = _free_port()
        folder = _exe(build).parent
        try:  # whisper can't open a path with accented letters (C:\Users\José); from its own folder it needn't see one
            model = os.path.relpath(model_path(build), folder)
        except ValueError:  # a model on another drive
            model = str(model_path(build))
        cmd = [
            str(_exe(build)), "-m", model, "--host", "127.0.0.1", "--port", str(self.port),
            "-l", "en", "-t", str(min(8, os.cpu_count() or 4)),
        ]
        logf = open(WHISPER_DIR / "server.log", "wb")
        try:
            self.proc = subprocess.Popen(
                cmd, stdout=logf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                creationflags=subprocess.CREATE_NO_WINDOW, cwd=str(folder),
            )
        except OSError as e:
            log.warning("Couldn't run %s: %s", cmd[0], e)
            return False
        finally:
            logf.close()  # the child has its own handle
        self._job = _close_with_us(self.proc)
        if self.dead:  # stopped just before it started
            self._kill()
            return False
        deadline = time.monotonic() + LOAD_TIMEOUT_S
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                return False
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{self.port}/", timeout=1).close()
                break
            except Exception:
                time.sleep(0.1)
        else:
            self._kill()
            return False
        try:  # the first request pays for GPU warm-up (~1 s); do it now, not on the user's first command
            self.post(_silence_wav(), timeout=LOAD_TIMEOUT_S)
        except Exception as e:
            log.debug("whisper warm-up failed: %s", e)
        return self.proc.poll() is None

    def post(self, wav: bytes, timeout: float) -> str:
        b = uuid.uuid4().hex
        fields = {"response_format": "json", "temperature": "0"}
        body = b"".join(
            f'--{b}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode() for k, v in fields.items()
        )
        body += (
            f'--{b}\r\nContent-Disposition: form-data; name="file"; filename="a.wav"\r\n'
            "Content-Type: audio/wav\r\n\r\n"
        ).encode() + wav + f"\r\n--{b}--\r\n".encode()
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/inference", body, {"Content-Type": f"multipart/form-data; boundary={b}"}
        )
        with urllib.request.urlopen(req, timeout=timeout) as r:
            out = json.loads(r.read())
        if "error" in out:
            raise RuntimeError(str(out["error"])[:200])
        return str(out.get("text") or "")

    def _kill(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.kill()
            try:
                self.proc.wait(5)
            except subprocess.TimeoutExpired:
                pass

    def stop(self) -> None:
        self.dead = True
        self.ready.clear()
        self._kill()


def _silence_wav(seconds: float = 0.5, rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(b"\x00\x00" * int(seconds * rate))
    return buf.getvalue()


def _close_with_us(proc: subprocess.Popen):
    """Put the server in a job object Windows closes when VIRA exits, however it exits."""
    try:
        from ctypes import wintypes

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CreateJobObjectW.restype = wintypes.HANDLE
        k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
        k32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]

        class Basic(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD), ("SchedulingClass", wintypes.DWORD),
            ]

        class Extended(ctypes.Structure):
            _fields_ = [
                ("Basic", Basic), ("IoInfo", ctypes.c_uint64 * 6), ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t), ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        job = k32.CreateJobObjectW(None, None)
        info = Extended()
        info.Basic.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not k32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info)):
            raise ctypes.WinError(ctypes.get_last_error())
        if not k32.AssignProcessToJobObject(job, int(proc._handle)):
            raise ctypes.WinError(ctypes.get_last_error())
        return job  # keep the handle open: closing it (or exiting) ends the server
    except Exception as e:
        log.debug("Couldn't tie whisper to VIRA's lifetime: %s", e)
        return None


atexit.register(stop)
