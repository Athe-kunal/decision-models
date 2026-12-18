"""Seeded row selections shared by training, evaluation and the analyses."""

import collections
from collections.abc import Callable
from collections.abc import Mapping
from collections.abc import Sequence
import json
import pathlib
import random

from decision_models import config
from decision_models.data import schema
from decision_models.data import storage

DEV_PER = 100  # Rows per dataset of the dev sample settings were chosen on.
DEV_SEED = config.SEED

Predicate = Callable[[schema.Example], bool]


def by_source(
    rows: Sequence[schema.Example],
) -> dict[str, list[schema.Example]]:
    """Rows grouped by their source dataset, in first-seen order."""
    groups: dict[str, list[schema.Example]] = collections.defaultdict(list)
    for row in rows:
        groups[row.source].append(row)
    return groups


def per_dataset(
    rows: Sequence[schema.Example], per: int, seed: int
) -> list[schema.Example]:
    """A fixed sample of up to `per` rows from each source dataset.

    Datasets are drawn in sorted order from one `random.Random(seed)`.
    """
    groups = by_source(rows)
    return _draw(groups, {k: per for k in groups}, random.Random(seed))


def _draw(
    pools: Mapping[str, list[schema.Example]],
    quotas: Mapping[str, int],
    rng: random.Random,
) -> list[schema.Example]:
    out = []
    for name in sorted(quotas):
        pool = pools[name]
        out.extend(rng.sample(pool, min(quotas[name], len(pool))))
    return out


def weighted(
    pools: Mapping[str, list[schema.Example]],
    weights: Mapping[str, float],
    total: int,
    seed: int,
) -> list[schema.Example]:
    """Draws without replacement, redistributing shares of exhausted pools."""
    active = sorted(k for k in pools if pools[k])
    rng = random.Random(seed)
    out = []
    while active and total:
        mass = sum(weights[k] for k in active)
        shares = {k: total * weights[k] / mass for k in active}
        full = [k for k in active if len(pools[k]) <= shares[k]]
        if not full:
            # Largest remainder with deterministic ties.
            quotas = {k: int(n) for k, n in shares.items()}
            order = sorted(active, key=lambda k: quotas[k] - shares[k])
            for k in order[: total - sum(quotas.values())]:
                quotas[k] += 1
            out.extend(_draw(pools, quotas, rng))
            break
        for k in full:
            out.extend(pools[k])
            total -= len(pools[k])
            active.remove(k)
    rng.shuffle(out)
    return out


def dev_rows(
    rows: Sequence[schema.Example], per: int, seed: int = DEV_SEED
) -> list[schema.Example]:
    """`per` rows per dataset of the dev part, drawn with `seed`.

    The rows the trainer evaluates on: never test rows, whatever `per` and
    `seed`. With per = DEV_PER this is the whole dev part, in its order.

    Raises:
      ValueError: If `per` exceeds DEV_PER (the dev part has no more rows).
    """
    if per > DEV_PER:
        raise ValueError(
            f"data.eval_per={per}: the dev part has {DEV_PER} rows per dataset"
        )
    dev = select_part(rows, "dev")
    return dev if per == DEV_PER else per_dataset(dev, per, seed)


def select_part(
    rows: Sequence[schema.Example], part: config.Part = "all"
) -> list[schema.Example]:
    """One part of the held-out split.

    "dev" is `per_dataset(rows, DEV_PER, DEV_SEED)`, the sample settings were
    chosen on; "test" is every other row, never used for a choice; "all" is
    every row.
    """
    if part == "all":
        return list(rows)
    dev = per_dataset(rows, DEV_PER, DEV_SEED)
    if part == "dev":
        return dev
    dev_ids = {r.id for r in dev}
    return [r for r in rows if r.id not in dev_ids]


def select_rows(
    rows: Sequence[schema.Example],
    cfg: config.RowsConfig,
    where: Predicate | None = None,
) -> list[schema.Example]:
    """`cfg`'s datasets and part of `rows`, filtered by `where`, then `per`.

    Rows keep their order in `rows` (the part only decides which stay), so
    the seeded `per` draw does not depend on how the part was sampled.
    """
    part_ids = {r.id for r in select_part(rows, cfg.part)}
    rows = [
        r
        for r in rows
        if r.id in part_ids
        and (cfg.datasets is None or r.source in cfg.datasets)
        and (where is None or where(r))
    ]
    return rows if cfg.per is None else per_dataset(rows, cfg.per, cfg.seed)


def select(
    cfg: config.RowsConfig, where: Predicate | None = None
) -> list[schema.Example]:
    """Loads `cfg.source` / `cfg.split` and selects rows as `select_rows`."""
    return select_rows(storage.load_examples(cfg.source, cfg.split), cfg, where)


def read_ids(path: str | pathlib.Path | None) -> set[str] | None:
    """The row ids in a JSON list file, or None without a file."""
    if path is None:
        return None
    return set(json.loads(pathlib.Path(path).read_text()))


def balanced(
    rows: Sequence[schema.Example], n: int, seed: int
) -> list[schema.Example]:
    """`n` rows taken round-robin over the datasets after a seeded shuffle."""
    groups = by_source(rows)
    rng = random.Random(seed)
    for name in sorted(groups):
        rng.shuffle(groups[name])
    out: list[schema.Example] = []
    i = 0
    while len(out) < n and any(i < len(v) for v in groups.values()):
        out += [
            groups[name][i] for name in sorted(groups) if i < len(groups[name])
        ][: n - len(out)]
        i += 1
    return out


def fixed_label_sources(
    rows: Sequence[schema.Example], max_labels: int = 5
) -> dict[str, list[schema.Example]]:
    """Datasets whose rows share one label set of <= `max_labels` options."""
    return {
        source: rs
        for source, rs in by_source(rows).items()
        if len({r.options for r in rs}) == 1
        and len(rs[0].options) <= max_labels
    }
