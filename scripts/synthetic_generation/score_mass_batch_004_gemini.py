#!/usr/bin/env python3
"""Score N173–N272 with the Gemini Developer Batch API and the frozen N92 rubric."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.mass import gemini_batch

if __name__ == "__main__":
    gemini_batch.main(description=__doc__)
else:
    # Keep one module object for existing imports, including injected API clients.
    sys.modules[__name__] = gemini_batch
