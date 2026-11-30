"""Lets the tests import the modules in ../src (they are plain scripts, not a package)."""

import sys
from pathlib import Path

ML_ROOT = Path(__file__).resolve().parents[1]
SRC = ML_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
