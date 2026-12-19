"""Compatibility entry point for the non-destructive dataset workflow."""

import os
os.environ["PYTHONHASHSEED"] = "42"

from scripts.prepare_dataset import main


if __name__ == "__main__":
    raise SystemExit(main())
