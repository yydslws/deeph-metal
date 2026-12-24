#!/usr/bin/env python3
"""Unified CLI entrypoint for the DeepH metal research campaign orchestrator."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from deeph_metal.campaign.cli import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main())
