"""Draw achieved bands in B's proportions from the frozen C training pool."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
import random


B_SHA = "fa188c8b15135a6d379a830ded07d1cbcd36e5307e1a02ff87adf24c8ef82561"
C_SHA = "e0c88926dbbdf48bf30c4c85a268c6250bc2826bfb7a00f967874783db5f0ea4"


def reference_counts(c_path, b_path):
    raw = b_path.read_bytes()
    if sha256(raw).hexdigest() != B_SHA or sha256(c_path.read_bytes()).hexdigest() != C_SHA:
        raise ValueError("Expected the frozen C training pool and B training histogram.")
    return Counter(json.loads(line)["overall"] for line in raw.splitlines())


def quotas(counts, draws):
    total = sum(counts.values())
    result = {band: draws * n // total for band, n in counts.items()}
    order = sorted(counts, key=lambda band: (-(draws * counts[band] % total), band))
    for band in order[:draws - sum(result.values())]:
        result[band] += 1
    return result


def epoch_sample(rows, counts, seed, epoch):
    """Fill integer quotas by shuffling within each band, cycling only if needed."""
    groups = defaultdict(list)
    for index, row in enumerate(rows):
        groups[row["overall"]].append(index)
    rng = random.Random(seed + epoch)
    result = []
    for band, needed in sorted(quotas(counts, len(rows)).items()):
        pool = groups[band]
        if needed and not pool:
            raise ValueError(f"No eligible essays for band {band}")
        while needed:
            chunk = rng.sample(pool, min(needed, len(pool)))
            result.extend(chunk)
            needed -= len(chunk)
    rng.shuffle(result)
    return result
