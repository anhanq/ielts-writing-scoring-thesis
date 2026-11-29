#!/usr/bin/env python3
"""Grade the 89 batch 005 production essays with Gemini High and prepare the Claude GUI handoff."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.mass import scoring
from scripts.mass.scoring import MASS_005

SOURCE = MASS_005.source
RUN = MASS_005.run
IDS = MASS_005.ids
PROTOCOL = MASS_005.protocol_name
packet = MASS_005.packet


if __name__ == "__main__":
    scoring.main("005-mass", description=__doc__)
