#!/usr/bin/env python3
"""Prepare blind Claude GUI groups and score batch 006 with the existing Gemini High rubric."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.mass import scoring

RUN = scoring.BATCH_006.run
PROTOCOL = scoring.BATCH_006.protocol_name
packet = scoring.BATCH_006.packet


if __name__ == "__main__":
    scoring.main("006", description=__doc__)
