"""Builds vision Parquet splits and a content-addressed image store."""

import collections
from collections.abc import Iterable
from collections.abc import Mapping
import dataclasses
import hashlib
import io
import json
import math
from pathlib import Path
import random
from typing import Any

import datasets
from PIL import Image

from decision_models import config
from decision_models.data import sampling
from decision_models.data import schema
from decision_models.data import storage
from decision_models.data.vision import adapters
from decision_models.data.vision import mix


@dataclasses.dataclass
class Source:
    """A text split folder, local vision JSONL or pinned Hub training split."""

    adapter: str
    weight: float
    path: str = ""
    images: str = ""
    repo: str = ""
    revision: str = ""
    subset: str | None = None


@dataclasses.dataclass
class Build:
    """Settings shared by the grounded and joint builds."""

    out: str
    sources: dict[str, Source]
    train_rows: int = 100000
    eval_per: int = 500
    eval_fraction: float = 0.1
    seed: int = config.SEED
    require_boxes: bool = False
    exclude_groups: str = ""


def _records(source: Source) -> Iterable[adapters.Row]:
    if source.repo:
        yield from datasets.load_dataset(
            source.repo,
            source.subset,
            split="train",
            revision=source.revision,
            streaming=True,
        )
    else:
        with Path(source.path).open(encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    yield json.loads(line)


def _image(value: Any, source: Source) -> Image.Image:
    if isinstance(value, Image.Image):
        return value.convert("RGB")
    if isinstance(value, dict) and value.get("bytes") is not None:
        with Image.open(io.BytesIO(value["bytes"])) as image:
            return image.convert("RGB")
    root = Path(source.images or Path(source.path).parent).resolve()
    path = (
        root / (value["path"] if isinstance(value, dict) else value)
    ).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Image outside source root: {path}")
    with Image.open(path) as image:
        return image.convert("RGB")


def image_id(image: Image.Image) -> str:
    """Hashes decoded RGB pixels and dimensions, independent of file names."""
    digest = hashlib.sha256(str(image.size).encode())
    digest.update(image.tobytes())
    return digest.hexdigest()


def _valid(item: adapters.Decision) -> bool:
    options = list(map(mix.normalize, item.options))
    return bool(
        item.question.strip()
        and len(options) >= 2
        and all(options)
        and len(options) == len(set(options))
        and type(item.gold) is int
        and 0 <= item.gold < len(options)
        and (
            item.boxes is None
            or all(
                0 <= x < u <= 1 and 0 <= y < v <= 1 for x, y, u, v in item.boxes
            )
        )
    )


def _rows(
    cfg: Build,
    images: Path,
    registry: Mapping[str, adapters.Adapter],
    counts: collections.Counter[str],
) -> Iterable[schema.Example]:
    blocked = (
        set(Path(cfg.exclude_groups).read_text().split())
        if cfg.exclude_groups
        else set()
    )
    for name, source in sorted(cfg.sources.items()):
        if source.adapter == "text":
            continue
        adapter = registry[source.adapter]
        for index, row in enumerate(_records(source)):
            decisions = list(adapter.decisions(row))
            if not decisions:
                counts["ineligible_records"] += 1
                continue
            image = _image(adapter.image(row), source)
            group = image_id(image)
            if group in blocked:
                counts["excluded"] += len(decisions)
                continue
            path = images / f"{group}.png"
            if not path.exists():
                image.save(path)
            context = adapter.context(row)
            for offset, item in enumerate(decisions):
                if not _valid(item):
                    counts["invalid"] += 1
                    continue
                identity = mix.key(
                    group, item.question, item.options, item.parts
                )
                ref = schema.ImageRef(
                    f"images/{path.name}",
                    None
                    if item.boxes is None
                    else tuple((x, y, u, v) for x, y, u, v in item.boxes),
                    item.evidence,
                    context,
                )
                example = schema.Example(
                    identity,
                    name,
                    item.parts,
                    item.question,
                    tuple(item.options),
                    item.gold,
                    group=group,
                    meta={"record": index, "offset": offset},
                    image=ref,
                    spans=item.spans,
                )
                # Avoid leaking the fixed positive slot of Visual7W in eval.
                order = list(range(len(item.options)))
                random.Random(f"{cfg.seed}:{identity}").shuffle(order)
                yield example.reordered(order)


def build(
    cfg: Build, registry: Mapping[str, adapters.Adapter] = adapters.ADAPTERS
) -> dict[str, Any]:
    """Builds one mix, reserving the same images across stages for a seed.

    Args:
      cfg: Source locations, target count and holdout policy.
      registry: Built-in or caller-supplied dataset adapters.

    Returns:
      Manifest with actual counts after exclusions and capacity limits.
    """
    if (
        cfg.eval_per < 1
        or not cfg.sources
        or cfg.train_rows < 1
        or not 0 < cfg.eval_fraction < 1
    ):
        raise ValueError(
            "Expected sources, positive train_rows and 0 < eval_fraction < 1"
        )
    checksums = {}
    for name, src in cfg.sources.items():
        if (
            (src.adapter not in registry and src.adapter != "text")
            or bool(src.repo) == bool(src.path)
            or (src.repo and not src.revision)
            or not math.isfinite(src.weight)
            or src.weight <= 0
        ):
            raise ValueError(f"Invalid source: {name}")
        if src.adapter == "text":
            if cfg.require_boxes or not src.path:
                raise ValueError(
                    "Text sources need a path and require_boxes=false"
                )
            folder = Path(src.path)
            if folder.resolve() == Path(cfg.out).resolve():
                raise ValueError("Output cannot overwrite the text input")
            for split in ("train", "eval"):
                with (folder / f"{split}.parquet").open("rb") as data:
                    checksums[f"{name}/{split}"] = hashlib.file_digest(
                        data, "sha256"
                    ).hexdigest()
        elif src.path:
            with Path(src.path).open("rb") as data:
                checksums[name] = hashlib.file_digest(
                    data, "sha256"
                ).hexdigest()
    out = Path(cfg.out)
    images = out / "images"
    images.mkdir(parents=True, exist_ok=True)
    counts: collections.Counter[str] = collections.Counter()
    rows = mix.deduplicate(_rows(cfg, images, registry, counts), counts)
    pools: dict[str, list[schema.Example]] = collections.defaultdict(list)
    held = []
    for row in rows:
        if cfg.require_boxes and (row.image is None or not row.image.boxes):
            counts["no_boxes"] += 1
            continue
        if (
            random.Random(f"{cfg.seed}:{row.group}").random()
            < cfg.eval_fraction
        ):
            held.append(row)
        else:
            pools[row.source].append(row)
    # Keep existing text splits intact. Sample each text folder as one
    # weighted pool while preserving original source labels for metrics.
    seen = {row.id for row in rows}
    for name, src in cfg.sources.items():
        if src.adapter != "text":
            continue
        for split, target in (("train", pools[name]), ("eval", held)):
            for row in storage.load_examples(src.path, split):
                if row.image is not None or row.id in seen:
                    raise ValueError(f"Expected unique text-only row: {row.id}")
                seen.add(row.id)
                target.append(row)
    held = sampling.per_dataset(held, cfg.eval_per, cfg.seed)
    weights = {name: src.weight for name, src in cfg.sources.items()}
    train = mix.sample(pools, weights, cfg.train_rows, cfg.seed)
    if not train or not held:
        raise ValueError(
            "Empty train or eval split. Check input groups and eval_fraction."
        )
    manifest: dict[str, Any] = {
        "config": dataclasses.asdict(cfg),
        "metadata_sha256": checksums,
        "dropped": dict(counts),
        "shortfall": cfg.train_rows - len(train),
    }
    for split, part in (("train", train), ("eval", held)):
        storage.save(storage.to_dataset(part), out / f"{split}.parquet")
        manifest[split] = dict(collections.Counter(r.source for r in part))
        manifest[f"{split}_evidence"] = dict(
            collections.Counter(
                r.image.evidence if r.image else "text_only" for r in part
            )
        )
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )
    return manifest


def main() -> None:
    """Builds vision decisions from a typed YAML mix."""
    cfg, _ = config.from_command_line(Build, __doc__ or "")
    print(json.dumps(build(cfg), indent=2))


if __name__ == "__main__":
    main()
