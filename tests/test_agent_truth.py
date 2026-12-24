"""Offline checks of the screen agent's honesty guards. No screen, mouse or model is used."""

import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import guard
import winutil
from actions import computer


def shot():
    return mock.Mock(box=(0, 0, 1000, 1000), to_screen=lambda x, y: (int(x), int(y)))


class Loops(unittest.TestCase):
    def run_clicks(self, n):
        run = computer.AgentRun("Deselect seat B9 and select E4")
        out = []
        for i in range(1, n + 1):
            r = run.review(i, {"action": "click", "target": "seat B9", "box_2d": [10, 10, 20, 20]}, shot())
            out.append(r)
            if isinstance(r, computer.Move):
                run.record(i, r, "at (1, 1)")
        return out

    def test_third_click_is_refused_then_stops(self):
        out = self.run_clicks(5)
        self.assertIsInstance(out[0], computer.Move)
        self.assertIsInstance(out[1], computer.Move)
        self.assertIsNone(out[2])  # told to try something else
        self.assertIsInstance(out[3], str)  # still at it: ends, and says it isn't done
        self.assertIn("wasn't working", out[3])


class Done(unittest.TestCase):
    def test_confirmed_adds_what_the_screen_shows(self):
        run = computer.AgentRun("select E4")
        with mock.patch.object(computer, "_verify_done", return_value=(True, "", "E4 is orange")):
            r = run.review(1, {"action": "done", "text": "Selected E4"}, shot())
        self.assertIn("E4 is orange", r)

    def test_unconfirmed_is_said_plainly(self):
        run = computer.AgentRun("select E4")
        with mock.patch.object(computer, "_verify_done", return_value=(False, "E4 not selected", "B9 selected")):
            self.assertIsNone(run.review(1, {"action": "done", "text": "Selected E4"}, shot()))
            self.assertIsNone(run.review(2, {"action": "done", "text": "Selected E4"}, shot()))
            r = run.review(3, {"action": "done", "text": "Selected E4"}, shot())
        self.assertTrue(r.startswith("NOT confirmed"))
        self.assertIn("B9 selected", r)


class BookButton(unittest.TestCase):
    def test_book_is_a_purchase_unless_asked(self):
        self.assertEqual(guard.label_category("Book Seats"), "buy")
        self.assertIsNotNone(guard.agent_step("Select seats E4 to E7", "click", "Book Seats", "", ""))
        self.assertIsNone(guard.agent_step("Select seats E4 to E7 and click Book Seats", "click", "Book Seats", "", ""))


class Scope(unittest.TestCase):
    def test_full_tab_title_falls_back_to_a_part(self):
        seen = []

        def find(t):
            seen.append(t)
            return 5 if t == "Example Cinema Movie Tickets and Showtimes" else 0

        with mock.patch.object(winutil, "find_window", side_effect=find), \
             mock.patch.object(winutil, "focus"), \
             mock.patch.object(winutil, "window_rect", return_value=(0, 0, 10, 10)), \
             mock.patch.object(winutil, "window_title", return_value="x"):
            box, where, hwnd = computer._scope_box("Example Cinema Movie Tickets and Showtimes | Example - Google Chrome")
        self.assertEqual(hwnd, 5)

    def test_no_match_uses_the_screen(self):
        with mock.patch.object(winutil, "find_window", return_value=0), \
             mock.patch.object(computer, "_monitor_box", return_value=((0, 0, 9, 9), "monitor 1")):
            self.assertEqual(computer._scope_box("Nothing Here Window"), ((0, 0, 9, 9), "monitor 1", 0))


if __name__ == "__main__":
    unittest.main()
