"""Package the frozen three-arm training data, blind inputs, and Colab training code."""
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.student_training.bundles import (
    ARMS, DATA, ROOT, DIRECT_ZIP as OUT, build_overall as build, jsonlines, read_release,
)
from scripts.student_training.bundles import main


if __name__ == "__main__":
    main(["overall", *sys.argv[1:]], default_dir=OUT.parent)
