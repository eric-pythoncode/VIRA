"""Offline checks of the no-key mode: nothing is opened, heard or said.

    python -m pytest tests
"""

import json
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
import conversation as conv
import gemini
import hearing
import learned
import offline
import tts
from runner import ToolResult

TOOLS = config.load_config(config.DEFAULT_CONFIG).tools


def calls(said):
    hit = offline.understand(said)
    return [(c.name, c.args) for c in hit[1]] if hit else None


class Commands(unittest.TestCase):
    def setUp(self):
        p = mock.patch.object(learned, "routines", lambda: {"study mode": {}})
        p.start()
        self.addCleanup(p.stop)

    def test_what_each_phrase_runs(self):
        for said, name, want in [
            ("Open Spotify.", "open_app", {"name": "Spotify"}),
            ("Hey VIRA, can you open Discord on monitor two please?", "open_app", {"name": "Discord", "monitor": "2"}),
            ("open YouTube", "open_website", {"url": "https://www.youtube.com"}),
            ("open example.com", "open_website", {"url": "https://example.com"}),
            ("Set the volume to 40%.", "volume", {"direction": "set", "amount": "40"}),
            ("turn it down", "volume", {"direction": "down"}),
            ("turn the volume up by twenty percent", "volume", {"direction": "up", "amount": "20"}),
            ("brightness to thirty", "brightness", {"percent": "30"}),
            ("pause the music", "media", {"command": "play_pause"}),
            ("next song", "media", {"command": "next"}),
            ("next tab", "browser_tab", {"action": "next"}),
            ("switch to the email tab", "browser_tab", {"action": "switch", "target": "email"}),
            ("switch to Chrome", "window", {"action": "focus", "title": "Chrome"}),
            ("close this window", "close_window", {"title": "active"}),
            ("move this to monitor 1", "move_window", {"title": "active", "monitor": "1"}),
            ("search for salt and pepper", "google_search", {"query": "salt+and+pepper"}),
            ("remind me in ten minutes to call and close the door", "set_reminder",
             {"when": "10 minutes", "message": "call and close the door"}),
            ("remind me to stretch in an hour", "set_reminder", {"when": "1 hour", "message": "stretch"}),
            ("remind me at 4:30 pm to leave", "set_reminder", {"when": "4:30 pm", "message": "leave"}),
            ("set a timer for five minutes", "set_reminder", {"when": "5 minutes"}),
            ("study mode", "run_routine", {"name": "study mode"}),
            ("start work mode", "work_mode", {}),
        ]:
            with self.subTest(said):
                got = calls(said)
                self.assertEqual([n for n, _ in got or []], [name])
                self.assertEqual({k: got[0][1].get(k) for k in want}, want)

    def test_every_call_fits_a_real_tool(self):
        for said in ("open a", "open youtube on monitor 2", "mute", "minimize", "snap chrome left", "scroll down",
                     "type hello", "list my reminders", "cancel my reminders", "system status", "lock the computer"):
            for name, args in calls(said):
                self.assertLessEqual(set(args), set(TOOLS[name].params), said)

    def test_reminder_times_are_ones_the_scheduler_reads(self):
        import scheduler

        for said in ("remind me in ten minutes to go", "remind me to go in an hour", "remind me at 4:30 pm to go",
                     "remind me tomorrow at 9 am to go", "set a timer for thirty seconds"):
            with self.subTest(said):
                self.assertGreater(scheduler.parse_due(calls(said)[0][1]["when"]), 0)

    def test_two_commands_in_one_breath(self):
        self.assertEqual([n for n, _ in calls("open YouTube and then mute")], ["open_website", "volume"])
        self.assertEqual(calls("open Salt and Pepper")[0][1]["name"], "Salt and Pepper")

    def test_unknown_things_run_nothing(self):
        for said in ("why is the sky blue", "write my essay", "play some jazz on the kitchen speaker", ""):
            self.assertIsNone(calls(said), said)


class Brain(unittest.TestCase):
    def setUp(self):
        self.b = offline.OfflineBrain()

    def test_unknown_explains_the_key_once(self):
        first = self.b.answer("why is the sky blue")
        self.assertIn("free", first.reply)
        self.assertIn("aistudio", self.b.take_show())
        self.assertNotIn("free", self.b.answer("why is the sky blue").reply)

    def test_goodbye_ends_and_dictation_is_left_to_the_conversation(self):
        self.assertTrue(self.b.answer("goodbye").end)
        self.assertEqual(self.b.answer("take dictation").calls, [])

    def test_yes_and_no_reach_a_pending_question(self):
        self.assertEqual(conv._resolve_confirm_decision(self.b.answer("yes", "run it?")), "approve")
        self.assertEqual(conv._resolve_confirm_decision(self.b.answer("no", "run it?")), "cancel")

    def test_results_are_spoken(self):
        def said(r):
            return self.b.follow_up_turn("x", [([], [r])]).reply

        self.assertIn("no app", said(ToolResult("open_app", ok=False, error="step 1 (open_app): LookupError: no app")))
        self.assertEqual(said(ToolResult("browser_tab", ok=True, outputs=["pressed ctrl+tab"])), "")
        self.assertIn("50 percent", said(ToolResult("system_status", ok=True, outputs=[json.dumps(
            {"cpu_percent": 3, "memory_used_percent": 50.2, "disk_free_gb": 9})])))

    def test_hearing_failure_is_an_error_not_silence(self):
        with mock.patch.object(hearing, "start"), mock.patch.object(hearing, "wait_ready", return_value=False):
            with self.assertRaises(RuntimeError):
                self.b.respond(np.zeros(1600, dtype=np.float32), 16000)


class NoKey(unittest.TestCase):
    def setUp(self):
        for p in (mock.patch.dict(os.environ, {"GEMINI_API_KEY": "", "GOOGLE_API_KEY": ""}),
                  mock.patch.object(gemini, "_client", None), mock.patch.object(conv, "_brain", None)):
            p.start()
            self.addCleanup(p.stop)

    def test_the_offline_brain_is_used(self):
        self.assertIsInstance(conv._get_brain(), offline.OfflineBrain)

    def test_the_windows_voice_speaks_even_with_local_voice_never(self):
        with mock.patch.object(tts, "_local_mode", return_value="never"), \
             mock.patch.object(tts, "speak_local", return_value=True) as local:
            tts.speak("hello")
        local.assert_called_once_with("hello")

    def test_gemini_tools_say_what_is_missing(self):
        with self.assertRaisesRegex(RuntimeError, "Gemini API key"):
            gemini.client()

    def test_skipping_the_offer_is_remembered(self):
        with mock.patch.object(gemini.getpass, "getpass") as ask:
            gemini.offer_key()  # GEMINI_API_KEY= is set but empty: already asked
        ask.assert_not_called()


if __name__ == "__main__":
    unittest.main()
