"""Keep C's per-band counts while reducing its Gemini label share."""

from collections import Counter, defaultdict
from fractions import Fraction
import random


def source_plan(bands, flags, match_gemini=276, match_total=541):
    counts = Counter(zip(bands, flags, strict=True))
    levels = sorted(set(bands))
    fixed = sum(counts[band, 1] for band in levels if band < 4)
    eligible = [band for band in levels if band >= 4]
    target = round(Fraction(len(bands) * match_gemini, match_total))
    eligible_total = sum(counts[band, 1] for band in eligible)
    if not 0 <= target - fixed <= eligible_total:
        raise ValueError("Infeasible Gemini target with fixed lower bands.")
    factor = Fraction(target - fixed, eligible_total)
    quotas = {band: counts[band, 1] * factor for band in eligible}
    allocations = {band: int(quotas[band]) for band in eligible}
    remainder = target - fixed - sum(allocations.values())
    # Largest remainders preserve the targeted total after integer rounding.
    for band in sorted(eligible, key=lambda b: (allocations[b] - quotas[b], b))[:remainder]:
        allocations[band] += 1
    plan = {}
    for band in levels:
        human, gemini = counts[band, 0], counts[band, 1]
        keep_gemini = allocations.get(band, gemini)
        extra_human = gemini - keep_gemini
        if not 0 <= extra_human <= human:
            raise ValueError(f"Cannot meet quota with at most two draws per essay at band {band}.")
        plan[band] = {"human": human, "gemini": gemini, "keep_gemini": keep_gemini,
                      "extra_human": extra_human}
    return plan


def source_draw(bands, flags, plan, seed, epoch):
    groups = defaultdict(list)
    for index, key in enumerate(zip(bands, flags, strict=True)):
        groups[key].append(index)
    rng = random.Random(f"modernbert_source_balance_v1/{seed}/{epoch}")
    indices = []
    for band, cell in plan.items():
        human, gemini = groups[band, 0], groups[band, 1]
        indices.extend(human)
        indices.extend(rng.sample(gemini, cell["keep_gemini"]))
        indices.extend(rng.sample(human, cell["extra_human"]))
    rng.shuffle(indices)
    return indices
