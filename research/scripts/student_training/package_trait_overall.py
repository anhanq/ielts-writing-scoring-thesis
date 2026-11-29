"""Package criterion supervision on the locked B/C rows, with label-free blind inputs."""
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.student_training.bundles import (
    ARMS, DATA, ROOT, DIRECT_ZIP, DIRECT_HASH, FIELDS, STUDENTS, TRAITS,
    build_traits as build, jsonlines, read_release,
)
from scripts.student_training.bundles import main


if __name__ == "__main__":
    main(["traits", *sys.argv[1:]], default_dir=DIRECT_ZIP.parent)
