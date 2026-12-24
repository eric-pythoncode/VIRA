"""Regression checks: PowerShell lookups, offline reminders, dragging, stopping whisper mid-load.

Nothing is clicked and no risky command is run.

    python -m pytest tests
"""

import sys
import unittest
from datetime import datetime
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
import guard
import hearing
import offline
import runner
import winutil
from actions import background, system
from actions.knowledge import is_read_only, run_command

TOOLS = config.load_config(config.DEFAULT_CONFIG).tools


class PowerShell(unittest.TestCase):
    def test_formatting_a_drive_is_not_a_lookup(self):
        for cmd in ("Format-Volume -DriveLetter D", "Format-Volume -DriveLetter D -Confirm:0",
                    "Get-Volume | Format-Volume"):
            with self.subTest(cmd):
                self.assertFalse(is_read_only(cmd))

    def test_formatting_output_still_is(self):
        for cmd in ("Get-Process | Format-Table Name", "dir | Format-List", "Get-Date | Format-Wide", "ps | ft"):
            with self.subTest(cmd):
                self.assertTrue(is_read_only(cmd))

    @unittest.skipUnless(sys.platform == "win32", "needs PowerShell")
    def test_other_alphabets_survive(self):
        out = run_command("Write-Output ([string][char]0xFC + [char]0x65E5); exit 3")
        self.assertEqual((out["output"], out["exit_code"]), ("\u00fc\u65e5", 3))


class OfflineReminders(unittest.TestCase):
    def when(self, said, now=datetime(2026, 1, 5, 14, 0)):
        with mock.patch.object(offline, "datetime", mock.Mock(now=lambda: now), create=True):
            return offline.understand(said)[1][0].args["when"]

    def due(self, said):
        import scheduler

        now = datetime(2026, 1, 5, 14, 0)
        return datetime.fromtimestamp(scheduler.parse_due(self.when(said, now), now)).strftime("%d %H:%M")

    def test_when(self):
        for said, due in {
            "remind me at 5 to call mom": "05 17:00",  # not in 5 minutes, and not 5 in the morning
            "remind me at 1 to call mom": "06 01:00",
            "remind me at five pm to call mom": "05 17:00",
            "remind me at 5:30 to call mom": "05 17:30",
            "remind me at 16:30 to call mom": "05 16:30",
            "remind me to call mom tomorrow at nine am": "06 09:00",
            "remind me in ten minutes to stretch": "05 14:10",
            "remind me in an hour to stretch": "05 15:00",
        }.items():
            with self.subTest(said):
                self.assertEqual(self.due(said), due)


class Drag(unittest.TestCase):
    ARGS = {"action": "drag", "x": "1", "y": "2", "image": "1", "to_x": "5", "to_y": "6"}

    def run_drag(self, checking):
        with mock.patch.object(winutil, "drag") as drag, \
                mock.patch.object(system, "_to_screen", lambda x, y, image: (int(x), int(y))), \
                mock.patch.object(system, "_name_at", lambda x, y: "Notes"), \
                mock.patch.object(guard, "checking", lambda: checking), \
                mock.patch.object(guard, "block") as block:
            return runner.run_tool(TOOLS["mouse"], dict(self.ARGS)), drag, block

    def test_the_tool_can_drag(self):
        result, drag, _ = self.run_drag(False)
        self.assertTrue(result.ok, result.error)
        drag.assert_called_once_with(1, 2, 5, 6)

    def test_it_asks_after_outside_content(self):
        result, drag, block = self.run_drag(True)
        self.assertFalse(result.ok)
        drag.assert_not_called()
        self.assertEqual(block.call_args[0][1], self.ARGS)


class Stopping(unittest.TestCase):
    def test_stopping_whisper_while_it_loads(self):
        s, tried = hearing._Server(), []

        def launch(build):
            tried.append(build)
            s.stop()
            return False

        with mock.patch.object(s, "_launch", launch), \
                mock.patch.object(hearing, "_exe", lambda b: Path(__file__)), \
                mock.patch.object(hearing, "model_path", lambda b: Path(__file__)):
            s.run()
        self.assertEqual(len(tried), 1)
        self.assertFalse(s.ready.is_set())

    def test_chrome_is_found_wherever_it_is(self):
        with mock.patch("actions.builtin._find_chrome", return_value=r"D:\x\chrome.exe"):
            p = mock.Mock()
            with mock.patch.object(background, "PROFILE", mock.Mock()):
                background._launch(p, headless=True)
        self.assertEqual(p.chromium.launch_persistent_context.call_args.kwargs.get("channel"), "chrome")


if __name__ == "__main__":
    unittest.main()
