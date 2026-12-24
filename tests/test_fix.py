"""Offline checks of fixing misheard words on the panel: no Gemini key, microphone or window needed.

    python -m unittest discover tests
"""

import sys
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
import conversation as conv
import dictation
import runner
from brain import Call

TOOLS = config.load_config(config.DEFAULT_CONFIG).tools
SPEECH = np.ones(8000, dtype=np.float32)


def turn(heard, reply="", *calls, end=False):
    return NS(heard=heard, reply=reply, calls=list(calls), end=end, hard=False, learned="", confirm_decision="")


class FakeBrain:
    history = []

    def __init__(self, first, during=None):
        self.first, self.during, self.answered, self.remembered = first, during, [], []

    def respond(self, audio, rate, pending_summary=None, on_heard=None, on_reply=None):
        on_heard(self.first.heard)
        if self.during:
            self.during()
        return self.first

    def answer(self, said, on_reply=None, was=""):
        self.answered.append((said, was))
        return turn(said, "Goodbye, sir.", Call("open_app", {"name": said.split()[-1]}), end=True)

    def remember(self, *a):
        self.remembered.append(a)

    def last_exchange(self):
        return None

    def take_show(self):
        return ""


class Fixing(unittest.TestCase):
    def setUp(self):
        self.ran, self.said = [], []
        cfg = config.Config(on_clap=[], tools=TOOLS)
        src = NS(rate=16000, flush=lambda: None, close=lambda: None, read=lambda *_: None)
        recordings = [SPEECH]
        speak = conv._speak

        def fake_tts(text, **_):
            self.said.append(text)
            return True

        for target, name, new in [
            (config, "load_settings", lambda *a: cfg), (config, "load_tools", lambda *a: TOOLS),
            (runner, "run_tool", self.run_tool), (conv, "hud", mock.Mock()), (conv, "status", mock.Mock()),
            (conv, "_beep", lambda *a: None), (conv, "_working_chime", lambda: None), (conv, "_Source", lambda: src),
            (conv, "memory", mock.Mock()), (conv, "screenwords", mock.Mock(words=lambda *a: [])),
            (conv.tts, "speak", fake_tts), (conv.tts, "stop", lambda: None), (conv, "_learn_from", lambda f: None),
            (conv, "record_utterance", lambda *a, **k: recordings.pop() if recordings else None),
            (conv, "BARGE_IN", False), (conv, "_speak", speak),
        ]:
            p = mock.patch.object(target, name, new)
            p.start()
            self.addCleanup(p.stop)
        for name in ("scheduler", "learned"):
            p = mock.patch.dict(sys.modules, {name: mock.Mock(note_result=lambda *a: "")})
            p.start()
            self.addCleanup(p.stop)
        self.addCleanup(conv._editing.clear)
        conv._fixes.queue.clear()

    def run_tool(self, tool, args):
        self.ran.append(args.get("name"))
        return runner.ToolResult(tool.name, ok=True)

    def talk(self, brain):
        with mock.patch.object(conv, "_get_brain", lambda: brain):
            conv.converse()

    def finish_later(self, was, said, delay=0.3):
        def go():
            time.sleep(delay)
            if said:
                conv._on_fix(was, said, [])
            conv._editing.clear()

        conv._editing.set()
        threading.Thread(target=go, daemon=True).start()

    def test_wrong_words_are_held_and_only_the_corrected_ones_run(self):
        b = FakeBrain(turn("open spatula", "Opening it, sir.", Call("open_app", {"name": "spatula"})),
                      during=lambda: self.finish_later("open spatula", "open Spotify"))
        self.talk(b)
        self.assertEqual(b.answered, [("open Spotify", "open spatula")])
        self.assertEqual(self.ran, ["Spotify"])
        self.assertNotIn("Opening it, sir.", self.said)

    def test_esc_lets_the_original_go_ahead(self):
        b = FakeBrain(turn("open Notes", "Opening it, sir.", Call("open_app", {"name": "Notes"}), end=True),
                      during=lambda: self.finish_later("open Notes", ""))
        self.talk(b)
        self.assertEqual((self.ran, b.answered), (["Notes"], []))

    def test_goodbye_does_not_end_it_before_the_fix_is_answered(self):
        b = FakeBrain(turn("that's all", "Very good, sir.", end=True),
                      during=lambda: self.finish_later("that's all", "open Paint"))
        self.talk(b)
        self.assertEqual(self.ran, ["Paint"])

    def test_fix_after_the_conversation_ended_starts_one(self):
        started = threading.Event()
        with mock.patch.object(conv, "on_wanted", started.set):
            conv._on_fix("open pain", "open Paint", [("pain", "Paint")])
        self.assertTrue(started.wait(1))
        b = FakeBrain(turn("unused"))
        self.talk(b)
        self.assertEqual(b.answered, [("open Paint", "open pain")])

    def test_later_steps_stop_once_the_words_are_corrected(self):
        conv._fixes.put(conv.Fix("a", "b", []))
        b = FakeBrain(turn("x"))
        done = [([Call("open_app", {"name": "Notes"})], [runner.ToolResult("open_app", ok=True)])]
        out = conv._run_tool_loop(b, "x", [Call("open_app", {"name": "Paint"})], "ok", False, prior_rounds=done)
        self.assertEqual((out[0], self.ran, len(b.remembered)), ("", [], 1))


class DictationFix(unittest.TestCase):
    def test_retypes_only_the_last_bit(self):
        screen = []
        win = mock.Mock(type_text=screen.extend, press=lambda key, times=1: screen.__delitem__(slice(-times, None)))
        with mock.patch.dict(sys.modules, winutil=win):
            d = dictation.Dictation()
            d.handle("Hello there.")
            d.handle("Meet at nine.")
            d.correct("Meet at nine.", "Meet at five.")
            self.assertEqual("".join(screen), "Hello there. Meet at five.")
            self.assertEqual(d.text, "Hello there. Meet at five.")


if __name__ == "__main__":
    unittest.main()
