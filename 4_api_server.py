"""Compatibility entry point for the authenticated local FastAPI service."""

import os
os.environ.setdefault("PYTHONHASHSEED", "42")

from backend.voice_studio.__main__ import main


if __name__ == "__main__":
    main()
