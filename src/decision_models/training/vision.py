"""Lazy image and citation targets for a vision DecisionModel."""

import dataclasses
from pathlib import Path

from PIL import Image

from decision_models.data import schema
from decision_models.data.vision import adapters


@dataclasses.dataclass(frozen=True)
class VisionInput:
    """RGB pixels and gold-only supervision in normalized xyxy coordinates."""

    image: Image.Image
    boxes: tuple[adapters.Box, ...] | None
    evidence: str


def load(row: schema.Example, root: str | Path) -> VisionInput:
    """Resolves one trainer row on demand, including after option shuffling.

    Args:
      row: An example produced by the vision builder.
      root: Local split directory containing the images folder.

    Returns:
      Pixels in original aspect ratio and optional gold evidence. Apply any
      crop or padding transform to both. Only the pixels are model inputs.
    """
    base = Path(root).resolve()
    path = (base / row.meta["image"]).resolve()
    if not path.is_relative_to(base):
        raise ValueError("Image outside split directory")
    boxes = row.meta["boxes"]
    with Image.open(path) as image:
        return VisionInput(
            image.convert("RGB"),
            None
            if boxes is None
            else tuple((x, y, u, v) for x, y, u, v in boxes),
            row.meta["evidence"],
        )
