"""Wake phrase: say "wake up vira" to start VIRA, the same as a double clap.

Speech recognition runs offline with Vosk, so room audio never leaves the
computer. The recognizer only listens for the phrases in config.yaml
(wake_phrases), which keeps it accurate and stops it from firing on other speech.
It can only hear words in its model's dictionary. "VIRA" isn't one, so it listens for words that
sound like the name instead (config.yaml: name_sounds_like).

vira.py pushes each mic block in with feed(). Recognition runs on its own
thread so the clap detector never stalls.

Setup (one time):
    pip install vosk
    Download https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip
    and unzip it into .cache/vosk/ (so .cache/vosk/vosk-model-small-en-us-0.15/ exists).
"""

from __future__ import annotations

import json
import logging
import os
import queue
import re
import threading
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

log = logging.getLogger("vira.wake")

MODEL_DIR = Path(__file__).resolve().parent / ".cache" / "vosk" / "vosk-model-small-en-us-0.15"
# Words close to "veera": listed so "wake up very early" is heard as itself, not as the wake phrase.
DECOYS = ("very", "virus", "every")
VOSK_RATE = 16000  # the model expects 16 kHz audio


def _model_dir() -> Path:
    """MODEL_DIR, or the folder of the same name inside it (what Windows' Extract All makes)."""
    inner = MODEL_DIR / MODEL_DIR.name
    return inner if inner.is_dir() and not (MODEL_DIR / "am").is_dir() else MODEL_DIR


def normalize(phrase: str) -> str:
    """Lowercase, letters and spaces only: the form Vosk returns."""
    return " ".join(re.sub(r"[^a-z' ]", " ", phrase.lower()).split())


class WakeListener:
    def __init__(self, phrases: list[str], on_wake: Callable[[str], None], input_rate: int,
                 name: str = "", sounds_like: Sequence[str] = ()) -> None:
        self.phrases = [p for p in phrases if p.strip()]  # as shown to the user
        self.name = name
        self.sounds_like = sounds_like
        self._heard_as: dict[str, str] = {}  # what the recognizer hears -> the phrase it means
        self.on_wake = on_wake
        self.input_rate = input_rate
        self._q: queue.Queue[np.ndarray] = queue.Queue(maxsize=500)
        self._reset = threading.Event()
        self._rec = None

    def start(self) -> bool:
        """Load the model and start listening. False (with a logged reason) if unavailable."""
        if not self.phrases:
            log.info("Wake phrase off (wake_phrases is empty in config.yaml).")
            return False
        try:
            import vosk
        except ImportError:
            log.warning("Wake phrase off: Vosk isn't installed (pip install vosk).")
            return False
        if not MODEL_DIR.is_dir():
            log.warning("Wake phrase off: speech model not found at %s (see wake.py).", MODEL_DIR)
            return False
        vosk.SetLogLevel(-1)  # Kaldi is very chatty on stderr
        folder = str(_model_dir())
        try:  # like whisper, Vosk can't open a path with accented letters; a relative one may avoid them
            folder = os.path.relpath(folder)
        except ValueError:  # started from another drive
            pass
        try:
            model = vosk.Model(folder)
        except Exception as e:
            log.warning("Wake phrase off: couldn't load the speech model in %s (%s). Unzip it again (see README.md); "
                        "the hotkey still works.", MODEL_DIR, e)
            return False
        self._heard_as = self._recognizable(lambda word: model.vosk_model_find_word(word) >= 0)
        self.phrases = [p for p in self.phrases if p in self._heard_as.values()]
        if not self.phrases:
            log.warning("Wake phrase off: it has no phrase it can recognize. The hotkey still works.")
            return False
        # "[unk]" soaks up everything else, so other speech doesn't get forced into a phrase.
        self._rec = vosk.KaldiRecognizer(model, VOSK_RATE, json.dumps([*self._heard_as, *self._decoys(), "[unk]"]))
        threading.Thread(target=self._run, name="wake", daemon=True).start()
        log.info("Wake phrase on: say %s.", " or ".join(f'"{p}"' for p in self.phrases))
        return True

    def _decoys(self) -> list[str]:
        """The wake phrases with the name swapped for an ordinary word that sounds like VIRA."""
        if self.name.lower() != "vira":
            return []
        swapped = {re.sub(rf"(?<!\w){re.escape(self.name)}(?!\w)", d, p, flags=re.I) for p in self.phrases for d in DECOYS}
        return sorted({normalize(p) for p in swapped} - set(self._heard_as))

    def _recognizable(self, known: Callable[[str], bool]) -> dict[str, str]:
        """{phrase the recognizer can hear: phrase it stands for}; warns about phrases it can't."""
        found: dict[str, str] = {}
        for phrase in self.phrases:
            forms = [phrase]
            if self.name:
                forms += [re.sub(rf"(?<!\w){re.escape(self.name)}(?!\w)", lambda _: s, phrase, flags=re.I)
                          for s in self.sounds_like]
            usable = []
            for form in forms:
                # Letters normalize() would drop (digits, accents) can't be heard: "wake up 7" isn't "wake up".
                if any(c.isalnum() and not (c.isascii() and c.isalpha()) for c in form):
                    continue
                words = normalize(form)
                if words and all(known(w) for w in words.split()):
                    usable.append(words)
            if not usable:
                log.warning("The wake phrase \"%s\" has a word the recognizer doesn't know. In config.local.yaml, set "
                            "name_sounds_like to everyday words that sound like the name.", phrase)
            for words in usable:
                found.setdefault(words, phrase)
        return found

    def feed(self, block: np.ndarray) -> None:
        """Hand over one mic block (float32). Never blocks; drops audio if it falls behind."""
        if self._rec is None:
            return
        try:
            self._q.put_nowait(block.copy())
        except queue.Full:
            pass

    def reset(self) -> None:
        """Forget buffered audio, e.g. after a conversation, so old speech can't trigger it."""
        self._reset.set()

    def _run(self) -> None:
        rec = self._rec
        while True:
            block = self._q.get()
            if self._reset.is_set():
                self._reset.clear()
                while not self._q.empty():
                    self._q.get_nowait()
                rec.Reset()
                continue
            if rec.AcceptWaveform(self._to_pcm16(block)):
                text = json.loads(rec.Result()).get("text", "")
            else:
                text = json.loads(rec.PartialResult()).get("partial", "")
            hit = next((p for heard, p in self._heard_as.items() if heard in text), None)
            if hit:
                rec.Reset()
                while not self._q.empty():
                    try:
                        self._q.get_nowait()
                    except queue.Empty:
                        break
                try:
                    self.on_wake(hit)
                except Exception:
                    log.exception("Wake callback failed.")

    def _to_pcm16(self, block: np.ndarray) -> bytes:
        """Mono float32 at the mic rate -> 16-bit PCM at 16 kHz."""
        x = block.astype(np.float32).reshape(-1)
        n_out = int(round(len(x) * VOSK_RATE / self.input_rate))
        if n_out <= 0:
            return b""
        resampled = np.interp(
            np.linspace(0, len(x) - 1, n_out), np.arange(len(x)), x
        )
        return (np.clip(resampled, -1.0, 1.0) * 32767).astype(np.int16).tobytes()
