"""Build the d1 T4 handoff from the same frozen input bytes as the previous students."""
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.student_training.bundles import (
    DIRECT_HASH as FROZEN, HERE, NOTEBOOKS, build_d1 as build,
)
from scripts.student_training.bundles import main


if __name__ == "__main__":
    main(["d1", *sys.argv[1:]], default_dir=NOTEBOOKS)
