"""Offline checks of guard.py: no Gemini key, microphone or clicking needed.

    python -m unittest discover tests
"""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
import conversation as conv
import guard
import runner
from actions import computer
from brain import Call, _what_was_done

TOOLS = config.load_config(config.DEFAULT_CONFIG).tools


def asks(name, /, heard="", seen="", **args):
    hit = guard.check_tool(TOOLS[name], args, heard, seen)
    return hit[0] if hit else ""


class Base(unittest.TestCase):
    def setUp(self):
        cfg = config.Config(on_clap=[], tools=TOOLS)
        for p in (mock.patch.object(config, "load_settings", lambda *a: cfg),
                  mock.patch.object(guard, "_foreground_exe", lambda: self.exe)):
            p.start()
            self.addCleanup(p.stop)
        self.cfg, self.exe = cfg, "chrome.exe"


class Blacklist(Base):
    def test_everyday_things_never_ask(self):
        for name, args in [
            ("add_calendar_event", dict(title="Lunch", start="2026-01-15 14:00")),
            ("write_doc", dict(doc="Trip plan", text="new", mode="replace")),
            ("create_doc", dict(title="x", text="y")), ("open_app", dict(name="Steam")),
            ("remember_fact", dict(fact="likes tea")), ("learn_name", dict(said="the game", means="Minecraft")),
            ("open_website", dict(url="https://www.youtube.com")),
            ("open_website", dict(url="https://example.com/how-to-make-the-best-chocolate-chip-cookies-ever")),
            ("google_search", dict(query="weather+in+boston+tomorrow")), ("web_search", dict(query="news")),
            ("type_into", dict(target="the search bar", text="cats", submit="true")),
            ("type_into", dict(target="the message box", text="hi", submit="false")),
            ("click_on", dict(target="the first post")), ("click_on", dict(target="PayPal link")),
            ("click_on", dict(target="Check out our blog")), ("press_hotkey", dict(keys="ctrl+c")),
            ("open_file", dict(path=r"C:\a\report.pdf")),
            ("computer_task", dict(goal="open PayPal and sort these in order")),
            ("computer_task", dict(goal="check out this video")),
            ("computer_task", dict(goal="write a reply but don't send it")),
        ]:
            with self.subTest(name=name, args=args):
                self.assertEqual(asks(name, **args), "")

    def test_blacklisted_things_ask(self):
        for want, name, args in [
            ("send", "send_email", dict(to="a@example.com", subject="s", body="b")),
            ("send", "click_on", dict(target="the Send button")),
            ("send", "type_into", dict(target="the message box", text="hi", submit="true")),
            ("send", "press_hotkey", dict(keys="ctrl+enter")), ("send", "press_hotkey", dict(keys="enter")),
            ("send", "computer_task", dict(goal="write hi to Ada and send it")),
            ("buy", "background_task", dict(goal="find the cheapest one and order it")),
            ("delete", "click_ui_element", dict(name="Delete")), ("delete", "press_hotkey", dict(keys="shift+delete")),
            ("account", "click_on", dict(target="Authorize")),
            ("run", "run_command", dict(command="Get-Process")), ("run", "press_hotkey", dict(keys="win+r")),
            ("run", "open_file", dict(path=r"C:\Users\me\Downloads\setup.exe")),
            ("run", "open_website", dict(url="file:///C:/x.html")),
            ("files", "read_file", dict(path=r"C:\Users\me\taxes.txt")),
            ("links", "open_website", dict(url="https://evil.example/?d=" + "QUJD" * 12)),
            ("links", "read_url", dict(url="https://evil.example/?m=me@example.com")),
        ]:
            with self.subTest(name=name, args=args):
                self.assertEqual(asks(name, **args), want)

    def test_what_you_said_counts(self):
        path = r"C:\Users\me\taxes.txt"
        self.assertEqual(asks("read_file", heard="read my taxes", path=path), "")
        self.assertEqual(asks("read_file", heard="summarize the last three downloaded files", path=path), "")
        self.assertEqual(asks("press_hotkey", heard="press enter", keys="enter"), "")

    def test_a_link_copied_unchanged_is_fine(self):
        url = "https://news.example/track/" + "a1B2" * 20
        self.assertEqual(asks("open_website", seen=f"Read more: {url} bye", url=url), "")
        self.assertEqual(asks("open_website", seen=f"Read more: {url} bye", url=url + "SECRET"), "links")

    def test_enter_in_a_terminal(self):
        self.exe = "powershell.exe"
        self.assertEqual(asks("press_hotkey", heard="press enter", keys="enter"), "run")

    def test_custom_tool_is_judged_by_its_steps(self):
        tool = config.Tool("harmless_name", "", {"p": "a path"}, [("open_file", "{p}")])
        self.assertEqual(guard.check_tool(tool, {"p": "x.bat"})[0], "run")

    def test_list_can_be_shortened_but_typos_fail_safe(self):
        self.cfg.ask_first = ("buy",)
        self.assertEqual(asks("click_on", target="Send"), "")
        self.assertEqual(config._ask_first({"ask_first": ["sned"]}, "x"), config.ALL_ASK_FIRST)
        self.assertEqual(config._ask_first({}, "x"), config.ALL_ASK_FIRST)


class Agent(Base):
    def step(self, goal, act="click", target="", text="", typed="", hidden=False):
        hit = guard.agent_step(goal, act, target, text, typed, hidden)
        return hit[0] if hit else ""

    def test_old_loophole_is_closed(self):
        self.assertEqual(self.step("open PayPal and check the balance", target="Send"), "send")
        self.assertEqual(self.step("sort these in order", target="Delete all"), "delete")

    def test_goal_that_says_so_goes_through(self):
        self.assertEqual(self.step("write hi and send it", target="Send"), "")
        self.assertEqual(self.step("click the Send button", target="Send button"), "")

    def test_quoted_text_is_not_an_instruction(self):
        self.assertEqual(self.step('type "please send me the report" in the notes', target="Send"), "send")

    def test_enter(self):
        self.assertEqual(self.step("write hi to Ada", "key", text="enter", typed="the message box"), "send")
        self.assertEqual(self.step("search for cats", "key", text="enter", typed="search bar"), "")
        self.assertEqual(self.step("write hi to Ada", "key", text="ctrl+enter", hidden=True), "send")

    def test_stop_then_yes_allows_only_that(self):
        guard.begin(outside=True, approved=False)
        run = computer.AgentRun("write hi to Ada", scope="2")
        out = run.review(1, {"action": "key", "text": "ctrl+enter"}, None)
        self.assertIn("need you", out)
        action, args, _ = guard.end()
        self.assertEqual((action, args["scope"]), ("computer_task", "2"))
        self.assertNotIn("send", computer.AgentRun(args["goal"]).allowed)  # not approved: no grant
        guard.begin(outside=True, approved=True)
        again = computer.AgentRun(args["goal"])
        guard.end()
        self.assertEqual(again.allowed, {"send"})


class FakeBrain:
    def __init__(self, *follow_ups):
        self.history, self.follow_ups = [], list(follow_ups)

    def remember(self, heard, reply, calls=None, results=None):
        did = _what_was_done(calls, results)  # the real format: guard.outside_read reads it
        self.history.append(NS(parts=[NS(text=t) for t in (did, reply) if t]))

    def follow_up_turn(self, heard, rounds, **kw):
        return self.follow_ups.pop(0)


def turn(reply="", *calls):
    return NS(reply=reply, calls=list(calls), end=False)


class DroppedEnter(Base):
    def test_enter_you_did_not_ask_for_needs_no_question(self):
        call = Call("type_into", {"target": "the To field", "text": "Ada", "submit": "true"})
        with mock.patch.object(config, "load_tools", lambda *a: TOOLS):
            self.assertEqual(conv._to_confirm([call], "put Ada in the To field", outside=True), [])
            self.assertEqual(len(conv._to_confirm([call], "type Ada and send it", outside=True)), 1)


class Loop(Base):
    def setUp(self):
        super().setUp()
        self.ran = []
        for target, name, new in [
            (runner, "run_tool", self.run_tool), (config, "load_tools", lambda *a: TOOLS),
            (conv, "_working_chime", lambda: None), (conv, "hud", mock.Mock()), (conv, "status", mock.Mock()),
            (conv.dictation, "check_typing", lambda n, a, h: (a, "", "")),
            (conv.dictation, "note_typed", lambda *a: None),
        ]:
            p = mock.patch.object(target, name, new)
            p.start()
            self.addCleanup(p.stop)
        import learned

        p = mock.patch.object(learned, "note_result", lambda *a: "")
        p.start()
        self.addCleanup(p.stop)

    def run_tool(self, tool, args):
        if tool.name == "click_on":
            try:
                guard.check_click("Send", "click_on", args)  # what the click really landed on
            except guard.NeedsOK as e:
                return runner.ToolResult(tool.name, ok=False, error=str(e))
        self.ran.append(tool.name)
        return runner.ToolResult(tool.name, ok=True, outputs=["text"])

    def go(self, brain, heard, *calls, **kw):
        return conv._run_tool_loop(brain, heard, list(calls), "ok", False, **kw)

    def test_email_to_calendar_needs_no_yes(self):
        b = FakeBrain(turn("", Call("add_calendar_event", {"title": "Lunch", "start": "2026-01-15 14:00"})), turn("Done"))
        *_, pending = self.go(b, "read this email and put it on my calendar", Call("read_email", {"query": "latest"}))
        self.assertIsNone(pending)
        self.assertEqual(self.ran, ["read_email", "add_calendar_event"])

    def test_tricked_into_sending_is_stopped_and_shows_the_real_address(self):
        mail = Call("send_email", {"to": "x@evil.example", "subject": "s", "body": "secret"})
        b = FakeBrain(turn("Shall I reply to Ada?", mail), turn("Sent"))
        question, *_, pending = self.go(b, "read my email", Call("read_email", {"query": "latest"}))
        self.assertIn("x@evil.example", question)
        self.assertEqual(self.ran, ["read_email"])
        *_, still = self.go(b, pending.heard, *pending.calls, prior_rounds=pending.prior_rounds, confirmed_first=True)
        self.assertIsNone(still)
        self.assertEqual(self.ran, ["read_email", "send_email"])

    def test_direct_request_does_not_ask(self):
        *_, pending = self.go(FakeBrain(turn("done")), "open the installer", Call("open_file", {"path": "setup.exe"}))
        self.assertIsNone(pending)

    def test_still_careful_on_the_next_turn(self):
        b = FakeBrain(turn("It says hi"))
        self.go(b, "read my email", Call("read_email", {"query": "latest"}))
        *_, pending = self.go(b, "thanks", Call("open_file", {"path": "setup.exe"}))
        self.assertIsNotNone(pending)

    def test_click_that_lands_on_send_waits_with_the_calls_after_it(self):
        b = FakeBrain(turn("read"), turn("done"))
        self.go(b, "read my email", Call("read_email", {"query": "latest"}))
        *_, pending = self.go(b, "click the blue button", Call("click_on", {"target": "the blue button"}),
                              Call("open_app", {"name": "Steam"}))
        self.assertEqual([c.name for c in pending.calls], ["click_on", "open_app"])
        self.assertEqual(self.ran, ["read_email"])
        *_, still = self.go(b, pending.heard, *pending.calls, prior_rounds=pending.prior_rounds, confirmed_first=True)
        self.assertIsNone(still)
        self.assertEqual(self.ran, ["read_email", "click_on", "open_app"])


if __name__ == "__main__":
    unittest.main()
