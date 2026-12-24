"""The assistant's name: VIRA by default, whatever the user sets otherwise. Offline."""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import brain
import config
import conversation
import tts
import wake


def cfg(text: str) -> config.Config:
    p = Path(tempfile.mkdtemp()) / "config.yaml"
    p.write_text(text, encoding="utf-8")
    return config.load_config(p)


def named(text: str):
    return mock.patch.object(config, "load_settings", return_value=cfg(text))


class Setting(unittest.TestCase):
    def test_default(self):
        for text in ("on_clap: []", "name:", 'name: "  "'):
            c = cfg(text)
            self.assertEqual((c.name, c.wake_phrases), ("VIRA", ["wake up VIRA"]))
            self.assertIn("veera", c.name_sounds_like)

    def test_custom_name_changes_the_wake_phrase_and_spelling(self):
        c = cfg("name: Nova\nvocabulary: [Spotify, nova]")
        self.assertEqual((c.name, c.wake_phrases, c.name_sounds_like), ("Nova", ["wake up Nova"], []))
        self.assertEqual(c.vocabulary, ["Nova", "Spotify"])

    def test_wake_phrase_can_still_be_off_or_your_own(self):
        self.assertEqual(cfg("name: Nova\nwake_phrases: []").wake_phrases, [])
        self.assertEqual(cfg('name: Nova\nwake_phrases: ["hey {name}", good morning]').wake_phrases, ["hey Nova", "good morning"])


class Used(unittest.TestCase):
    def test_prompt(self):
        with named("name: Nova"):
            self.assertIn("You are Nova,", brain.system_prompt())

    def test_goodbye(self):
        with named("name: Nova"):
            self.assertTrue(conversation.is_goodbye("Bye, Nova."))
            self.assertFalse(conversation.is_goodbye("bye vira"))
        with named("on_clap: []"):
            self.assertTrue(conversation.is_goodbye("bye Vera"))

    def test_drop_name(self):
        with named("on_clap: []"):
            self.assertEqual(config.drop_name("Hey VIRA, take dictation"), "take dictation")
            self.assertEqual(config.drop_name("open Discord, Vera"), "open Discord")
            self.assertEqual(config.drop_name("remind me to call Vera"), "remind me to call Vera")

    def test_said_as_a_word(self):
        with named("on_clap: []"):
            self.assertEqual(tts._sayable("I'm VIRA, sir."), "I'm Vira, sir.")


class Wake(unittest.TestCase):
    WORDS = {"wake", "up", "nova", "veera", "vera", "know", "va"}

    def heard_as(self, phrase, name, sounds=()):
        w = wake.WakeListener([phrase], print, 44100, name=name, sounds_like=sounds)
        return w._recognizable(self.WORDS.__contains__)

    def test_known_name(self):
        self.assertEqual(self.heard_as("wake up Nova", "Nova"), {"wake up nova": "wake up Nova"})

    def test_unknown_name_uses_sound_alikes(self):
        self.assertEqual(self.heard_as("wake up VIRA", "VIRA", ["veera", "vera"]),
                         {"wake up veera": "wake up VIRA", "wake up vera": "wake up VIRA"})

    def test_unhearable_name_never_becomes_plain_wake_up(self):
        for name in ("Xqzzy", "7", "Зоя"):
            with self.assertLogs("vira.wake", "WARNING"):
                self.assertEqual(self.heard_as(f"wake up {name}", name), {})


if __name__ == "__main__":
    unittest.main()
