"""Imported first by the scripts people run: says what's wrong instead of a SyntaxError on an old Python.

Keep this file readable by old Pythons (no f-strings with 3.12 syntax, no new features).
"""

import sys

if sys.version_info < (3, 12):
    sys.exit(
        "VIRA needs Python 3.12, 3.13 or 3.14; this is Python %d.%d.\n"
        "Get 3.14 from https://www.python.org/downloads/windows/, delete the .venv folder,\n"
        "then make it again with: py -3.14 -m venv .venv" % sys.version_info[:2]
    )
