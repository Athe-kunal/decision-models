"""Finds image rows that a text-only decision model answers without looking.

A row is text-answerable when the model picks the gold option, image removed,
under every one of `passes` option orders. A pure guess survives K passes with
probability (1/options)^K. The remaining rows' ids, one per line, feed
`Build.keep_ids`; `<out>.json` gives per-source counts.

Usage:
  decision-models-filter-vision model=runs/text_ultrabert_380m \
      split=data/splits/vision_grounded_pool out=data/keep/vision_grounded.txt
"""

import collections
from collections.abc import Sequence
import dataclasses
import json
from pathlib import Path
import random
from typing import Protocol

import torch

from decision_models import config
from decision_models import models
from decision_models.data import schema
from decision_models.data import storage


class Scorer(Protocol):
    """Anything that scores options, e.g. a `base.DecisionModel`."""

    def score(self, examples: Sequence[schema.Example]) -> list[torch.Tensor]:
        """S [K] per example."""
        ...


@dataclasses.dataclass
class Filter:
    """Settings for one filtering pass.

    Attributes:
      model: Encoder run directory trained on text decisions.
      split: Split folder whose train rows are filtered.
      out: Where to write the kept ids.
      passes: Option orders a row must be answered under to be dropped.
      batch: Rows per scoring call.
      seed: Seeds the option orders.
      exempt: Sources kept whole, unscored. For yes/no sources the filter
        drops whichever answer the text model leans to, skewing the rest.
    """

    model: str = config.MISSING
    split: str = config.MISSING
    out: str = config.MISSING
    passes: int = 3
    batch: int = 64
    seed: int = config.SEED
    exempt: list[str] = dataclasses.field(default_factory=list)


def text_answerable(
    model: Scorer,
    rows: Sequence[schema.Example],
    passes: int,
    seed: int,
    batch: int = 64,
) -> list[bool]:
    """Whether each row's gold wins, image removed, under every order."""
    hits = [True] * len(rows)
    for p in range(passes):
        shown = []
        for row in rows:
            order = list(range(len(row.options)))
            random.Random(f"{seed}:{p}:{row.id}").shuffle(order)
            shown.append(dataclasses.replace(row.reordered(order), image=None))
        for start in range(0, len(shown), batch):
            chunk = shown[start : start + batch]
            for i, (row, s) in enumerate(
                zip(chunk, model.score(chunk), strict=True)
            ):
                hits[start + i] &= int(s.argmax()) == row.gold
    return hits


def main() -> None:
    """Writes the ids of train rows the text model cannot answer."""
    cfg, _ = config.from_command_line(Filter, __doc__ or "")
    if cfg.passes < 1:
        raise ValueError("passes must be >= 1")
    rows = storage.load_examples(cfg.split, "train")
    scored = [r for r in rows if r.source not in cfg.exempt]
    model = models.load(config.ModelRef(kind="encoder", path=cfg.model))
    answered = text_answerable(model, scored, cfg.passes, cfg.seed, cfg.batch)
    found = {r.id for r, h in zip(scored, answered, strict=True) if h}
    hits = [r.id in found for r in rows]
    out = Path(cfg.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        "".join(f"{r.id}\n" for r, h in zip(rows, hits, strict=True) if not h)
    )
    total = collections.Counter(r.source for r in rows)
    dropped = collections.Counter(
        r.source for r, h in zip(rows, hits, strict=True) if h
    )
    summary = {
        "config": dataclasses.asdict(cfg),
        "sources": {
            name: {
                "rows": n,
                "text_answerable": dropped[name],
                "kept": n - dropped[name],
            }
            for name, n in sorted(total.items())
        },
    }
    out.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary["sources"], indent=2))


if __name__ == "__main__":
    main()
