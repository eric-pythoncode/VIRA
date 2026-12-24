---
description: Look up a word's meaning in the browser, e.g. "define serendipity" or "what does ubiquitous mean".
params:
  word: The word to define
steps:
  - open_url: {url: "https://www.merriam-webster.com/dictionary/{word}", browser: chrome}
---
This is a tool skill: it has 'steps', the same ones config.yaml's tools use, and {word} is
filled in from what you said. Copy this file without the leading _ (or run
python skills.py new "my skill") and VIRA can use it on your next request.
