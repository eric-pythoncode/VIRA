"""Offline checks that tools report what really happened. Every window call is mocked; no real window is touched."""

import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import brain
import winutil
from actions import builtin, system


class CloseWindow(unittest.TestCase):
    def test_still_open_is_an_error(self):
        with mock.patch.object(winutil, "find_window", return_value=7), \
             mock.patch.object(winutil, "window_title", return_value="Doc"), \
             mock.patch.object(winutil, "close_window"), \
             mock.patch.object(winutil, "window_gone", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "still open"):
                system.close_window("doc")

    def test_closed_says_closed(self):
        with mock.patch.object(winutil, "find_window", return_value=7), \
             mock.patch.object(winutil, "window_title", return_value="Doc"), \
             mock.patch.object(winutil, "close_window"), \
             mock.patch.object(winutil, "window_gone", return_value=True):
            self.assertEqual(system.close_window("doc"), "closed Doc")


class FocusWindow(unittest.TestCase):
    def test_focus_that_did_not_happen_is_an_error(self):
        with mock.patch.object(winutil, "find_window", return_value=7), \
             mock.patch.object(winutil, "window_title", return_value="Doc"), \
             mock.patch.object(winutil, "focus"), \
             mock.patch.object(winutil, "in_front", return_value=False), \
             mock.patch.object(winutil, "foreground", return_value=(9, "Other", "x.exe")):
            with self.assertRaisesRegex(RuntimeError, "Other"):
                system.window("focus", "doc")


class OpenUrl(unittest.TestCase):
    def test_says_where_it_opened(self):
        with mock.patch.object(builtin, "_find_chrome", return_value=None), \
             mock.patch.object(builtin.os, "startfile", create=True), \
             mock.patch.object(builtin.webbrowser, "open"):
            out = builtin.open_url("https://example.com", browser="chrome")
        self.assertIn("example.com", out)
        self.assertIn("Chrome wasn't found", out)

    def test_chrome(self):
        with mock.patch.object(builtin, "_find_chrome", return_value="chrome.exe"), \
             mock.patch.object(builtin, "_detached_popen"):
            self.assertIn("in Chrome", builtin.open_url("https://example.com", browser="chrome"))


class OpenApps(unittest.TestCase):
    def test_grouped_without_titles(self):
        wins = [{"title": "secret a", "app": "chrome.exe", "minimized": False},
                {"title": "secret b", "app": "chrome.exe", "minimized": False},
                {"title": "n", "app": "Obsidian.exe", "minimized": True}]
        with mock.patch.object(winutil, "list_windows", return_value=wins):
            out = brain.open_apps()
            ctx = brain.live_context(True)
        self.assertEqual(out, "chrome (2 windows), obsidian (minimized)")
        self.assertIn(out, ctx)
        self.assertNotIn("secret", ctx.split("Apps with a window")[1].split("\n")[0])

    def test_failure_is_quiet(self):
        with mock.patch.object(winutil, "list_windows", side_effect=OSError):
            self.assertEqual(brain.open_apps(), "")


class Prompt(unittest.TestCase):
    def test_rule_present_and_note_prefix_kept(self):
        self.assertIn("BEFORE the actions ran", brain.TEXT_TURN_INSTRUCTIONS)
        self.assertIn("[What the assistant did:", brain.TEXT_TURN_INSTRUCTIONS)


if __name__ == "__main__":
    unittest.main()
