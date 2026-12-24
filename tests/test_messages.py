"""Offline checks of what a new user is told: Python version, pasted key, how to start talking."""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import gemini
import vira
import wake


class OldPython(unittest.TestCase):
    def test_says_which_versions_work(self):
        code = (Path(gemini.__file__).parent / "require_python.py").read_text(encoding="utf-8")
        with mock.patch.object(sys, "version_info", (3, 11, 1)), self.assertRaisesRegex(SystemExit, r"3\.12.*this is Python 3\.11"):
            exec(code, {})


class PastedKey(unittest.TestCase):
    def offer(self, pasted, checks):
        """Run the offer; returns (what .env holds, what was printed)."""
        env = Path(tempfile.mkdtemp()) / ".env"
        with mock.patch.dict(os.environ), mock.patch.object(gemini, "ENV_PATH", env), \
             mock.patch.object(gemini, "_at_terminal", return_value=True), mock.patch("builtins.print") as out, \
             mock.patch.object(gemini.getpass, "getpass", side_effect=pasted), \
             mock.patch.object(gemini, "check_key", side_effect=checks):
            os.environ.pop("GEMINI_API_KEY", None)
            os.environ.pop("GOOGLE_API_KEY", None)
            gemini.offer_key()
        return env.read_text(encoding="utf-8").strip(), " ".join(str(c.args[0]) for c in out.call_args_list)

    def test_good_key_is_saved(self):
        saved, said = self.offer(["good"], [True])
        self.assertEqual(saved, "GEMINI_API_KEY=good")
        self.assertIn("works", said)

    def test_wrong_key_is_not_saved_and_is_asked_again(self):
        saved, said = self.offer(["bad", "good"], [False, True])
        self.assertEqual(saved, "GEMINI_API_KEY=good")
        self.assertIn("didn't accept", said)

    def test_enter_after_a_wrong_key_skips(self):
        self.assertEqual(self.offer(["bad", ""], [False])[0], "GEMINI_API_KEY=")

    def test_offline_key_is_kept_but_not_called_working(self):
        saved, said = self.offer(["good"], [None])
        self.assertEqual(saved, "GEMINI_API_KEY=good")
        self.assertIn("couldn't check", said)


class EnvFile(unittest.TestCase):
    def test_any_way_windows_saves_it_is_read(self):
        for encoding in ("utf-8", "utf-8-sig", "utf-16"):
            env = Path(tempfile.mkdtemp()) / ".env"
            env.write_text("GEMINI_API_KEY=abc\nVIRA_X=1\n", encoding=encoding)
            with self.subTest(encoding), mock.patch.object(gemini, "ENV_PATH", env), mock.patch.dict(os.environ, clear=True):
                gemini.load_env()
                self.assertEqual(os.environ.get("GEMINI_API_KEY"), "abc")
                gemini._save_key("new")  # and it is rewritten without losing the rest
                self.assertEqual(env.read_text(encoding="utf-8").split(), ["VIRA_X=1", "GEMINI_API_KEY=new"])


class Background(unittest.TestCase):
    def test_nobody_is_asked_when_there_is_no_window(self):
        r = subprocess.run([sys.executable, "-c", "import gemini; print(gemini._at_terminal())"],
                           stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=30,
                           cwd=Path(gemini.__file__).parent)
        self.assertEqual(r.stdout.strip(), "False", r.stderr)


class WakeModel(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp()) / "model"
        p = mock.patch.object(wake, "MODEL_DIR", self.dir)
        p.start()
        self.addCleanup(p.stop)

    def test_doubled_folder_is_found(self):
        (self.dir / "model" / "am").mkdir(parents=True)
        self.assertEqual(wake._model_dir(), self.dir / "model")
        (self.dir / "am").mkdir()
        self.assertEqual(wake._model_dir(), self.dir)

    def test_broken_model_turns_the_wake_phrase_off_instead_of_crashing(self):
        self.dir.mkdir()
        self.assertFalse(wake.WakeListener(["wake up vera"], print, 44100).start())


class Ready(unittest.TestCase):
    def test_lists_only_the_ways_that_work(self):
        self.assertEqual(vira.ready_message("", "ctrl+alt+j", True), "Ready: press Ctrl+Alt+J or double clap, then talk.")
        self.assertEqual(vira.ready_message("wake up vira", "ctrl+alt+j", True),
                         'Ready: say "wake up vira", press Ctrl+Alt+J or double clap, then talk.')
        self.assertEqual(vira.ready_message("", "ctrl+alt+j", False), "Ready: press Ctrl+Alt+J, then talk.")
        self.assertIn("no way to start", vira.ready_message("", "", False))


if __name__ == "__main__":
    unittest.main()
