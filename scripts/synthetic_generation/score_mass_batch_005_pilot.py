#!/usr/bin/env python3
"""Prepare the blind Claude GUI packet and score N273–N283 with Gemini High Batch API."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.mass import scoring
from scripts.mass.scoring import PILOT_005

SOURCE = PILOT_005.source
RUN = PILOT_005.run
IDS = PILOT_005.ids
GUI_PROMPT = PILOT_005.chat_prompt
packet = PILOT_005.packet


if __name__ == "__main__":
    scoring.main("005-pilot", description=__doc__)
