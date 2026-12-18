"""Global image grouping and capacity-aware sampling without replacement."""

import collections
from collections.abc import Iterable
from collections.abc import Mapping
import hashlib
import json
import math
import random
import unicodedata

from decision_models.data import schema


def normalize(text: str) -> str:
    """Preserves signs, decimals and units when comparing answer choices."""
    return " ".join(unicodedata.normalize("NFKC", text).split()).casefold()


def key(
    group: str,
    question: str,
    options: Iterable[str],
    parts: tuple[schema.Part, ...] = (),
) -> str:
    """Identifies the input across sources and permutations."""
    fields = [group, normalize(question), sorted(map(normalize, options))]
    if parts:
        fields.append([(p.name, normalize(p.text)) for p in parts])
    return hashlib.sha256(json.dumps(fields).encode()).hexdigest()


def deduplicate(
    rows: Iterable[schema.Example], counts: collections.Counter[str]
) -> list[schema.Example]:
    """Drops all conflicting copies and prefers annotated duplicates."""
    unique: dict[str, schema.Example] = {}
    conflicts: set[str] = set()
    for row in rows:
        if row.id in conflicts:
            counts["conflicting"] += 1
            continue
        previous = unique.get(row.id)
        if previous is None:
            unique[row.id] = row
        elif normalize(previous.answer) != normalize(row.answer):
            del unique[row.id]
            conflicts.add(row.id)
            counts["conflicting"] += 2
        else:
            counts["copies"] += 1
            if (
                (previous.image is None or previous.image.boxes is None)
                and row.image is not None
                and row.image.boxes is not None
            ):
                unique[row.id] = row
    return list(unique.values())


def sample(
    pools: Mapping[str, list[schema.Example]],
    weights: Mapping[str, float],
    total: int,
    seed: int,
) -> list[schema.Example]:
    """Redistributes exhausted quotas over remaining positive weights.

    Uses largest remainders for integer quotas. Never repeats a row.
    """
    rng = random.Random(seed)
    active = sorted(k for k in pools if pools[k])
    remaining = total
    result = []
    while remaining and active:
        mass = sum(weights[k] for k in active)
        shares = {k: remaining * weights[k] / mass for k in active}
        full = [k for k in active if len(pools[k]) <= shares[k]]
        if full:
            for k in full:
                result.extend(pools[k])
                remaining -= len(pools[k])
                active.remove(k)
            continue
        quota = {k: math.floor(shares[k]) for k in active}
        order = sorted(active, key=lambda k: quota[k] - shares[k])
        for k in order[: remaining - sum(quota.values())]:
            quota[k] += 1
        for k in active:
            result.extend(rng.sample(pools[k], quota[k]))
        break
    rng.shuffle(result)
    return result
