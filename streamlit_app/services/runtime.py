from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def runtime_python() -> Path:
    """Find an isolated inference environment without importing its ML stack here."""
    configured = os.environ.get("SIGNOVA_ISHARAH_PYTHON")
    candidates = [Path(configured)] if configured else []
    for environment in (".venv-isharah", ".venv"):
        candidates.extend((ROOT / environment / "Scripts" / "python.exe",
                           ROOT / environment / "bin" / "python"))
    candidates.append(Path(sys.executable))
    return next((path for path in candidates if path.is_file()), Path(sys.executable))


def probe_runtime(modules: tuple[str, ...]) -> tuple[str, ...]:
    python = runtime_python()
    script = (
        "import importlib.util,json,sys;"
        f"names={modules!r};"
        "print(json.dumps({n: bool(importlib.util.find_spec(n)) for n in names}))"
    )
    try:
        completed = subprocess.run([str(python), "-c", script], cwd=ROOT, capture_output=True,
                                   text=True, timeout=12, check=True)
        found = json.loads(completed.stdout.strip().splitlines()[-1])
    except (subprocess.SubprocessError, OSError, ValueError, IndexError):
        return tuple(f"Could not inspect runtime: {python}")
    return tuple(f"Python package in {python.parent.parent.name}: {name}"
                 for name, present in found.items() if not present)
