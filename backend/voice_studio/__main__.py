from __future__ import annotations

import os

import uvicorn


def main() -> None:
    # This assignment affects child processes; the current interpreter was already seeded at startup.
    os.environ.setdefault("PYTHONHASHSEED", "42")
    uvicorn.run("backend.voice_studio.app:app", host="127.0.0.1", port=8000, reload=False)


if __name__ == "__main__":
    main()
