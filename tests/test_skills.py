"""Offline checks of skills.py: no Gemini key, microphone or window needed.

    python -m unittest discover tests
"""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
import guard
import learned
import runner
import skills
from actions import assistant

GOOD_TOOL = "---\ndescription: Open the test page, e.g. \"open test\".\nparams:\n  q: query\nsteps:\n  - open_url: https://x.test/{q}\n---\nnotes"
INSTRUCTIONS = "---\ndescription: When I say wrap up.\n---\nSay goodbye, then lock the screen."


class Skills(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        p = mock.patch.object(skills, "DIR", self.dir)
        p.start()
        self.addCleanup(p.stop)

    def put(self, name, text):
        (self.dir / name).write_text(text, encoding="utf-8")

    def test_a_tool_file_becomes_a_tool_with_its_params(self):
        self.put("Open Test.md", GOOD_TOOL)
        tools, notes, broken = skills.load()
        self.assertEqual((list(tools), notes, broken), (["open_test"], [], {}))
        self.assertEqual(tools["open_test"].params, {"q": "query"})
        self.assertEqual(tools["open_test"].steps, [("open_url", "https://x.test/{q}")])

    def test_text_without_steps_is_instructions_for_the_prompt(self):
        self.put("wrap_up.md", INSTRUCTIONS)
        self.assertEqual(skills.load()[0], {})
        self.assertIn("wrap_up: When I say wrap up.", skills.prompt())
        self.assertIn("lock the screen", skills.prompt())

    def test_examples_and_other_files_are_ignored(self):
        self.put("_draft.md", GOOD_TOOL)
        self.put("notes.txt", GOOD_TOOL)
        self.assertEqual(skills.load(), ({}, [], {}))

    def test_a_broken_file_is_reported_and_the_others_still_load(self):
        self.put("good.md", GOOD_TOOL)
        self.put("nodesc.md", "---\nsteps:\n  - open_url: https://x.test\n---\n")
        self.put("noheader.md", "just text")
        self.put("badaction.md", "---\ndescription: d\nsteps:\n  - no_such_action: 1\n---\n")
        self.put("empty.md", "---\ndescription: d\n---\n")
        tools, _, broken = skills.load()
        self.assertEqual(list(tools), ["good"])
        self.assertEqual(sorted(broken), ["badaction.md", "empty.md", "nodesc.md", "noheader.md"])
        self.assertIn("unknown action", broken["badaction.md"])

    def test_two_files_cannot_share_a_name(self):
        self.put("a.md", GOOD_TOOL)
        self.put("b.md", GOOD_TOOL.replace("---\ndescription", "---\nname: a\ndescription", 1))
        self.assertEqual(list(skills.load()[2]), ["b.md"])

    def test_new_makes_a_file_that_loads_and_will_not_overwrite(self):
        path = skills.new("Open my class")
        self.assertEqual(path.name, "open_my_class.md")
        self.assertEqual(list(skills.load()[0]), ["open_my_class"])
        with self.assertRaises(skills.SkillError):
            skills.new("open my class")

    def test_editing_a_skill_changes_the_stamp(self):
        before = skills.stamp()
        self.put("x.md", GOOD_TOOL)
        self.assertNotEqual(before, skills.stamp())

    def test_skills_reach_config_tools_but_never_replace_one(self):
        self.put("fresh.md", GOOD_TOOL)
        self.put("open_app.md", GOOD_TOOL)  # a built-in tool's name
        cfg = config._parse_config(config.DEFAULT_CONFIG)
        self.assertIn("fresh", cfg.tools)
        self.assertNotEqual(cfg.tools["open_app"].description, "Open the test page, e.g. \"open test\".")
        self.assertIn("open_app", config.BROKEN_TOOLS)


DARK = '[{"tool": "brightness", "args": {"percent": "3"}}, {"tool": "media", "args": {"command": "play_pause"}}]'


class MadeByVoice(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.ran = []
        cfg = config.Config(on_clap=[], tools=config.load_config(config.DEFAULT_CONFIG).tools)
        for p in (mock.patch.object(skills, "DIR", self.dir), mock.patch.object(config, "load_settings", lambda *a: cfg),
                  mock.patch.object(runner, "run_tool", self.fake_run), mock.patch("hud.action", lambda *a: None)):
            p.start()
            self.addCleanup(p.stop)
        learned.new_conversation()
        self.addCleanup(learned.new_conversation)
        self.fail_first = False

    def fake_run(self, tool, args=None):  # never touches the real screen, volume or media
        self.ran.append((tool.name, dict(args or {})))
        bad = self.fail_first and len(self.ran) == 1
        return runner.ToolResult(tool.name, ok=not bad, error="no can do" if bad else None)

    def test_made_skill_is_a_tool_that_runs_each_step(self):
        msg = assistant.create_skill("Dark mode", "Dim everything", DARK)
        self.assertIn("made skill 'dark_mode'", msg)
        tool = config.load_tools()["dark_mode"]
        self.assertIn('"dark mode"', tool.description)
        (name, value), = tool.steps
        self.assertEqual(name, "run_tools")
        assistant.run_tools(**value)
        self.assertEqual(self.ran, [("brightness", {"percent": "3"}), ("media", {"command": "play_pause"})])
        self.assertTrue(skills.read(self.dir / "dark_mode.md")["voice"])

    def test_a_failed_step_does_not_stop_the_rest_and_is_reported(self):
        self.fail_first = True
        with self.assertRaises(RuntimeError) as e:
            assistant.run_tools([{"tool": "brightness", "args": {"percent": "3"}}, {"tool": "media", "args": {"command": "play_pause"}}])
        self.assertEqual(len(self.ran), 2)
        self.assertIn("1 step(s) worked", str(e.exception))
        self.assertIn("no can do", str(e.exception))

    def test_nothing_that_needs_a_yes_or_does_not_exist_can_be_made_or_run(self):
        for steps in ('[{"tool": "run_command", "args": {"command": "dir"}}]', '[{"tool": "nope", "args": {}}]',
                      '[{"tool": "read_email", "args": {"query": "x"}}]', "not json"):
            with self.subTest(steps=steps), self.assertRaises(ValueError):
                assistant.create_skill("bad", "", steps)
        self.assertEqual(list(self.dir.iterdir()), [])
        with self.assertRaises(RuntimeError):  # a hand-edited file can't sneak one in either
            assistant.run_tools([{"tool": "run_command", "args": {"command": "dir"}}])
        self.assertEqual(self.ran, [])

    def test_never_overwrites_a_file_you_wrote_but_replaces_its_own(self):
        (self.dir / "dark_mode.md").write_text(GOOD_TOOL, encoding="utf-8")
        before = (self.dir / "dark_mode.md").read_text(encoding="utf-8")
        with self.assertRaises(ValueError):
            assistant.create_skill("dark mode", "", DARK)
        self.assertEqual((self.dir / "dark_mode.md").read_text(encoding="utf-8"), before)
        assistant.create_skill("night", "", DARK)
        self.assertIn("updated skill", assistant.create_skill("night", "", '[{"tool": "volume", "args": {"direction": "down", "amount": "10"}}]'))
        self.assertIn("volume", (self.dir / "night.md").read_text(encoding="utf-8"))

    def test_cannot_take_the_name_of_a_built_in_tool(self):
        with self.assertRaises(ValueError):
            assistant.create_skill("open app", "", DARK)

    def test_save_that_as_uses_what_was_just_done(self):
        with self.assertRaises(ValueError):
            assistant.create_skill("again", "", "recent")
        learned.note_result("brightness", {"percent": "3"}, True)
        assistant.create_skill("again", "", "recent")
        assistant.run_tools(**config.load_tools()["again"].steps[0][1])
        self.assertEqual(self.ran, [("brightness", {"percent": "3"})])

    def test_delete_only_removes_ones_made_by_voice(self):
        assistant.create_skill("dark mode", "", DARK)
        (self.dir / "mine.md").write_text(GOOD_TOOL, encoding="utf-8")
        self.assertIn("deleted", assistant.delete_skill("dark mode"))
        self.assertFalse((self.dir / "dark_mode.md").exists())
        with self.assertRaises(PermissionError):
            assistant.delete_skill("mine")
        with self.assertRaises(LookupError):
            assistant.delete_skill("nothing")
        self.assertIn("mine", assistant.list_skills())

    def test_the_guard_looks_inside_a_skill(self):
        risky = {"steps": [{"tool": "type_into", "args": {"target": "the message box", "text": "hi", "submit": "true"}}]}
        self.assertEqual(guard.check_step("run_tools", risky)[0], "send")
        calm = {"steps": [{"tool": "brightness", "args": {"percent": "3"}}]}
        self.assertIsNone(guard.check_step("run_tools", calm))


if __name__ == "__main__":
    unittest.main()
