"""Select a production batch or scoring packet from the project root."""
import argparse
import os
from pathlib import Path
import sys

from scripts.mass import scoring


GENERATORS = {
    "001": "run_mass_production",
    **{f"{i:03d}": f"run_mass_batch_{i:03d}" for i in range(2, 8)},
}
# N081–N172 were generated in two batches but jointly graded as one N92 packet.
EARLY_SCORERS = {"001": "score_mass_production_gemini", "n92": "score_mass_n92"}


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m scripts.mass", description=__doc__)
    commands = parser.add_subparsers(dest="workflow", required=True)
    generation = commands.add_parser("batch", help="Generation, status and export by batch")
    generation.add_argument("selection", choices=GENERATORS)
    grading = commands.add_parser("score", help="Scoring by frozen packet")
    grading.add_argument("selection", choices=[*EARLY_SCORERS, "004", *scoring.FIXED_PACKETS, "007"])
    for command in (generation, grading):
        command.add_argument("options", nargs=argparse.REMAINDER, help="Arguments of the selected runner")

    args = parser.parse_args(argv)
    options = args.options or ["--help"]
    if args.workflow == "score" and args.selection not in EARLY_SCORERS:
        return scoring.main(args.selection, options, prog=f"{parser.prog} score {args.selection}")

    # Start the original runner with the same interpreter. Several generations
    # record the runner's file digest and path as part of the frozen plan.
    runners = GENERATORS if args.workflow == "batch" else EARLY_SCORERS
    folder = Path(__file__).resolve().parents[1] / "synthetic_generation"
    script = folder / (runners[args.selection] + ".py")
    os.execv(sys.executable, [sys.executable, str(script), *options])


if __name__ == "__main__":
    main()
