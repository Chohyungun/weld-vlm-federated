"""Command-line entry point for checkpoint-safe pause and resume."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from followup_ops.control import main

if __name__ == "__main__":
    raise SystemExit(main())
