"""Lazy image and citation targets for a vision DecisionModel."""

import dataclasses
from pathlib import Path

from PIL import Image

from decision_models.data import schema


@dataclasses.dataclass(frozen=True)
class VisionInput:
    """RGB pixels and gold-only supervision in normalized xyxy coordinates."""

    image: Image.Image
    boxes: tuple[schema.Box, ...] | None
    evidence: str


def load(row: schema.Example, root: str | Path) -> VisionInput | None:
    """Resolves one trainer row on demand, including after option shuffling.

    Args:
      row: An example produced by the vision builder.
      root: Local split directory containing the images folder.

    Returns:
      None for text-only rows. Otherwise pixels in original aspect ratio
      and optional gold evidence. Transform both when cropping or padding.
    """
    if row.image is None:
        return None
    base = Path(root).resolve()
    path = (base / row.image.path).resolve()
    if not path.is_relative_to(base):
        raise ValueError("Image outside split directory")
    with Image.open(path) as image:
        return VisionInput(
            image.convert("RGB"),
            row.image.boxes,
            row.image.evidence,
        )
