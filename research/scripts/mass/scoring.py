"""Batch-specific inputs for Gemini High and blind Claude GUI scoring."""
import argparse
from dataclasses import dataclass
from pathlib import Path
import sys

from scripts.mass import gemini_batch
from scripts.synthetic_generation import plan_mass_batch_005 as design_005
from scripts.synthetic_generation import run_mass_batch_002 as generation
from scripts.synthetic_generation import run_mass_batch_006 as generation_006
from scripts.synthetic_generation import run_mass_batch_007 as generation_007


@dataclass(frozen=True)
class ScoringBatch:
    source: Path
    run: Path
    display_prefix: str
    ids: tuple[str, ...] | None = None
    protocol_name: str | None = None
    chat_prompt: str | None = None
    exported_protocol: str | None = "blind/TASK2_PROTOCOL.txt"

    def packet(self, run, *, prepare=False):
        ids = self.ids
        if ids is None:
            plan = generation.load(self.source)
            ids = tuple(job["review_id"] for job in plan["jobs"])

        rows, entries, digest = gemini_batch.packet(
            run, prepare=prepare, source_dir=self.source, ids=ids,
            exported_protocol=self.exported_protocol,
        )
        if prepare:
            protocol = self.protocol_name or f"TASK2_PROTOCOL_{ids[0]}_{ids[-1]}.txt"
            files = {
                protocol: entries[ids[0]]["request"]["systemInstruction"]["parts"][0]["text"],
                "CHAT_PROMPT.txt": self.chat_prompt or gemini_batch.n92.GUI_PROMPT.replace(
                    "TASK2_PROTOCOL_N92.txt", protocol
                ),
            }
            for start in range(0, len(ids), 20):
                group = ids[start:start + 20]
                files[f"{group[0]}-{group[-1]}.json"] = gemini_batch.routing._json(
                    [rows[rid] for rid in group]
                )
            gemini_batch.routing._freeze_files(run / "claude_handoff", files, "handoff_manifest.json")
        return rows, entries, digest


PILOT_005 = ScoringBatch(
    source=design_005.RUN / "pilot", run=design_005.SCORING / "batch_005_pilot",
    display_prefix="ielts-b005-pilot", ids=tuple(f"N{i:03d}" for i in range(273, 284)),
    protocol_name="TASK2_PROTOCOL_N273_N283.txt",
    chat_prompt="""Grade all 11 essays in N273-N283.json using TASK2_PROTOCOL_N273_N283.txt from Project Context. Treat each essay as an independent submission. Judge it against its own question and the supplied rubric. Copy evidence verbatim from that essay, preserving spelling and punctuation.

Return a downloadable UTF-8 JSON Lines file named N273-N283.jsonl. Write one complete object per line in input order, following the protocol schema for all four criterion ratings, rationales and evidence, the uncertainty fields, and naturalness. Check that N273 through N283 each appear exactly once. If delivery is interrupted, preserve the complete records and identify any remaining IDs separately.
""",
)
MASS_005 = ScoringBatch(
    source=design_005.RUN / "mass", run=design_005.SCORING / "batch_005_mass",
    display_prefix="ielts-b005-mass", ids=tuple(f"N{i:03d}" for i in range(284, 373)),
    protocol_name="TASK2_PROTOCOL_N284_N372.txt",
)
BATCH_006 = ScoringBatch(
    source=generation_006.RUN, run=design_005.SCORING / "batch_006",
    display_prefix="ielts-b006", protocol_name="TASK2_PROTOCOL_BATCH_006.txt",
)
FIXED_PACKETS = {"005-pilot": PILOT_005, "005-mass": MASS_005, "006": BATCH_006}


def for_wave(number):
    if number < 1:
        raise ValueError("Use a positive wave number")
    return ScoringBatch(
        source=generation_007.wave_folder(number),
        run=design_005.SCORING / "batch_007" / f"wave_{number:03d}",
        display_prefix=f"ielts-b007-w{number:03d}",
    )


def main(batch, argv=None, *, description=None, prog=None):
    if batch == "004":
        # This batch's Claude handoff was frozen separately from the Gemini run.
        return gemini_batch.main(argv=argv, prog=prog, description=description or gemini_batch.__doc__)
    if batch == "007":
        args = sys.argv[1:] if argv is None else argv
        parser = argparse.ArgumentParser(
            prog=prog,
            usage="%(prog)s --wave NUMBER {prepare,status,submit,collect,recover} ...",
            description="Select the batch 007 wave. Add --help after the action for its options.",
            add_help=False,
        )
        parser.add_argument("--wave", type=int, required=True)
        if list(args) in (["-h"], ["--help"]):
            parser.print_help()
            return
        wave, argv = parser.parse_known_args(args)
        if wave.wave < 1:
            parser.error("Use a positive wave number")
        spec = for_wave(wave.wave)
        prog = f"{parser.prog} --wave {wave.wave}"
    else:
        spec = FIXED_PACKETS[batch]
    gemini_batch.main(
        run=spec.run, packet_loader=spec.packet, display_prefix=spec.display_prefix, argv=argv, prog=prog,
        description=description or f"Prepare blind Claude groups and score batch {batch} with Gemini High.",
    )
