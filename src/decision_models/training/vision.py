"""Load pixels lazily. Spatial targets stay on the shared Example."""

from pathlib import Path

from PIL import Image

from decision_models.data import schema
from decision_models.data.vision import open_image


def load(row: schema.Example, root: str | Path) -> Image.Image | None:
    """Loads RGB pixels from a split directory, or None for text-only rows."""
    if row.image is None:
        return None
    return open_image(Path(root), row.image.path)
