"""Ensure awzeal-core's python/ and tools/ directories are importable in standalone pytest runs."""
from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
for _sub in ("python", "tools"):
    _p = str(_REPO_ROOT / _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)
