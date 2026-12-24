# VIRA: Your Own Virtual Assistant
## Your assistant, your machine, your data


**VIRA** is short for **VIR**tual **A**ssistant. That's only the default: you can [call it whatever you like](#change-the-name).

A small panel in the corner of your screen shows what it's doing:

| Idle | Listening |
|---|---|
| <img src="screenshots/idle.png" width="230" alt="Idle: a slim strip with the name VIRA"> | <img src="screenshots/listening.png" width="340" alt="Listening: your words appear as you say them"> |

| Thinking | Speaking |
|---|---|
| <img src="screenshots/thinking.png" width="340" alt="Thinking: the question How do I reverse a list in Python?"> | <img src="screenshots/speaking.png" width="340" alt="Speaking: What's the tallest mountain in the world? Mount Everest, at about 8,849 meters above sea level."> |

Code and worked steps stay on the panel, with a Copy button (example questions; answers like these need the free Gemini key):

<img src="screenshots/answer.png" width="340" alt="An answer about reversing a Python list, with a code example and a Copy button">

Windows only for now. Works on Python 3.12, 3.13 and 3.14 (3.12 is what it's used with every day).

Your voice is turned into words on your own PC with [whisper.cpp](https://github.com/ggml-org/whisper.cpp). A Gemini API key is optional, but it's free and makes VIRA far more capable:

| | No key | Free Gemini key |
|---|---|---|
| Hearing | whisper, on your PC | whisper, on your PC (Gemini is the backup) |
| Understanding | a fixed set of commands: apps, windows, tabs, volume, media, reminders, dictation, your skills | anything, in your own words |
| Questions, web search, summaries | no | yes |
| Reads your screen, does multi-step jobs | no | yes |
| Voice | the Windows voice | natural Gemini voice |

**What leaves your PC.** Conversation logs, memory and settings are always stored locally. With a key, Google gets what you said as text, the recent conversation, facts and names VIRA has saved about you, the title of the window in front, the names of open apps, names read off your screen, and any screenshots, files or emails you ask about. It gets your audio only when whisper isn't installed or can't answer. Without a key, none of that is sent.

Controls mouse and keyboard, use at your own caution
Embedded blacklist does not stop all prompt injection, stay safe

# Setup

You need Windows 10 or 11, a microphone and about 3 GB of free space (less without an NVIDIA GPU).

**Pick your path:** [I've never used Python](#never-used-python-start-here) or [I already have Python](#already-have-python).

## Never used Python? Start here

You don't need VS Code or any coding. You'll install Python, download VIRA and paste a few commands.

**1. Install Python 3.14.** Don't use the big download button: it gives you 3.15, which doesn't work with VIRA yet.
- Go to https://www.python.org/downloads/windows/ and find the newest **Python 3.14** in the list. Click its **Windows installer (64-bit)**.
- Run it and tick **Add python.exe to PATH** at the bottom *before* clicking Install Now.

**2. Install the Visual C++ runtime** from Microsoft: https://aka.ms/vs/17/release/vc_redist.x64.exe. Speech recognition needs it. If it says it's already installed, close it.

**3. Download VIRA.**
- At the top of this GitHub page, click the green **Code** button, then **Download ZIP**.
- Right-click the ZIP, choose **Extract All**, and extract it to `C:\VIRA`.
- Open folders until you see `vira.py`. That's the VIRA folder.

**4. Open a command window there.** In that folder, click the address bar at the top of the window, type `cmd` and press Enter. A black window opens.

**5. Paste these one at a time**, pressing Enter after each. Wait for the `C:\...>` line to come back before the next one.
```
py -3.14 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python setup_whisper.py
python vira.py
```
- After the second one, the line should start with `(.venv)`.
- The third and fourth download a lot, so they can take a while.
- The last one starts VIRA. It offers to add a [Gemini key](#the-gemini-key): paste one, or press Enter to skip.

**6. Talk to it.** When you see a line with `Ready: press Ctrl+Alt+J`, press those three keys, wait for the beep and say "open YouTube". Keep the black window open; closing it stops VIRA.

**Next time:** do step 4 again, then paste:
```
.venv\Scripts\activate
python vira.py
```

## Already have Python

Needs **3.12, 3.13 or 3.14** (`py --list` shows yours; 3.15 doesn't work yet). Clone the repo, open a terminal in its folder, and run this with your version:
```
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python setup_whisper.py          # speech recognition; add --cpu to skip the NVIDIA build
python launcher.py --check       # is the config (and every skill) valid?
python vira.py                 # Ctrl+C to stop
```
**In VS Code or PowerShell**, `activate` is often blocked ("running scripts is disabled"). Run this first; it only affects that terminal:
```
Set-ExecutionPolicy -Scope Process Bypass
```
Check that the prompt starts with `(.venv)` before running `pip`. You need to activate again in every new terminal.

`setup_whisper.py` downloads ~1.2 GB with an NVIDIA GPU (hears you in a fraction of a second), or ~160 MB without one (~2 s per command). It needs the [Visual C++ runtime](https://aka.ms/vs/17/release/vc_redist.x64.exe), which you may already have.

## The Gemini key

Optional, free and recommended. Sign in at https://aistudio.google.com/apikey, create a key and copy it. VIRA asks for it on the first start, checks that it works and saves it. **Nothing shows while you paste, which is normal.**

To add or change it later, open the `.env` file next to `vira.py` in Notepad, set the line below and restart VIRA:
```
GEMINI_API_KEY=your-key
```

## Wake phrase (optional)

Lets you say "wake up VIRA" (say it "VEER-uh") instead of pressing keys. Get VIRA working first, then:
1. Download https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip
2. In the VIRA folder, open `.cache` and make a folder in it called `vosk`.
3. Extract the ZIP into that `vosk` folder.
4. Restart VIRA. The `Ready:` line now mentions the wake phrase.

## Stuck?

| What you see | What to do |
|---|---|
| `python` opens the Microsoft Store, or `py` isn't recognized | Python isn't installed or isn't on PATH. Run its installer again and tick **Add python.exe to PATH**, then open a new window. |
| `running scripts is disabled on this system` | Use `cmd` instead of PowerShell, or run `Set-ExecutionPolicy -Scope Process Bypass` first. |
| `No module named 'numpy'` or `'dotenv'` | The line doesn't start with `(.venv)`. Run `.venv\Scripts\activate` again. |
| `can't open file ... vira.py` | The window is in the wrong folder. Open it from the folder that has `vira.py`. |
| `pip install` fails on Pillow | You're on Python 3.15. Install 3.14, delete the `.venv` folder and make it again with `py -3.14 -m venv .venv`. |
| `VIRA needs Python 3.12, 3.13 or 3.14` | Same fix: install 3.14, delete `.venv`, make it again. |
| `whisper didn't start`, or a message about `MSVCP140.dll` or `VCOMP140.dll` | Install the [Visual C++ runtime](https://aka.ms/vs/17/release/vc_redist.x64.exe). Then run `python setup_whisper.py --check`. |
| `Wake phrase off: couldn't load the speech model` | The download is incomplete. Delete `.cache\vosk` and do the [wake phrase steps](#wake-phrase-optional) again. The hotkey works meanwhile. |
| It beeps but never hears you | In Windows Settings > Privacy & security > Microphone, turn on microphone access and **Let desktop apps access your microphone**. |
| `Hotkey ctrl+alt+j is taken` | Another app uses it. Set a different `hotkey` in `config.local.yaml` (see below). |
| `The wake phrase ... has a word the recognizer doesn't know` | Set `name_sounds_like`: see [Change the name](#change-the-name). The hotkey works meanwhile. |
| It gets words wrong | Run `python hearing_test.py` and add names to `vocabulary`. |

Anything else: look at the end of `data\logs\vira.log`.

# Running and settings

Other ways to run it:
```
python vira.py --background    # no window; keeps running after you close the console
python vira.py --startup on    # start in the background when you sign in (off to undo)
python vira.py --restart       # replace the running copy with a fresh one
python vira.py --stop          # stop it
```
Log: `data/logs/vira.log`. Only one copy runs at a time.

**Make it yours:** copy `config.local.example.yaml` to `config.local.yaml` for your own hotkey, wake phrase, startup routine and names VIRA should hear right. It's git-ignored, so it stays private.

**Optional extras** (put in `.env`; see `.env.example`): calendar (`VIRA_CALENDAR_ICS_URL`), email (`VIRA_IMAP_HOST`/`_USER`/`_PASSWORD`), a different mic (`VIRA_INPUT_DEVICE`). Google Docs editing and a hidden-browser mode need one more step each — see `gdocs.py`'s header and `python -m playwright install chromium`.

## Change the name

1. If you don't have a `config.local.yaml` yet, copy `config.local.example.yaml` and name the copy `config.local.yaml`.
2. Open it in Notepad and add this line (or remove the `# ` in front of the one that's there):
```
name: Nova
```
3. Restart it: press Ctrl+C in its window, then run `python vira.py` again.

The new name is used in its answers, on the panel and in the wake phrase, which becomes "wake up Nova". Files and commands keep their names, so you still start it with `python vira.py`.

The wake phrase only works with words its offline recognizer knows. If the log says it doesn't know your name, add everyday words that sound like it:
```
name: Kaelo
name_sounds_like: [kay low]
```

# Capabilities
> Use mouse and keyboard
> Read screen and analyze
> Remember things

Without a key, say "help" to see the commands it knows, or try one without running it: `python offline.py "open youtube and mute"`.

# Skill mode
Make your own skill by voice that the assistant will be able to call (making one by voice needs a key; running it doesn't)

# DIY
[Change the assistant's name](#change-the-name), skills, model, etc.

# Tests
```
pip install -r requirements-dev.txt
python -m pytest tests
```
They run offline: no key, mic or clicking.

# License
[MIT](LICENSE)
