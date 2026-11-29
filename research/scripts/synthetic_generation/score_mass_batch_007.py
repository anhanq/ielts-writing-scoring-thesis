#!/usr/bin/env python3
"""Score one exported batch 007 wave with Gemini High and create its blind Claude GUI groups."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.mass import scoring


def packet(run, number, *, prepare=False):
    return scoring.for_wave(number).packet(run, prepare=prepare)


if __name__ == "__main__":
    scoring.main("007", description=__doc__)
