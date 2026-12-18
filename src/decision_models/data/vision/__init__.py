"""Single-image decisions with optional spatial evidence."""

from pathlib import Path

from PIL import Image


def open_image(root: Path, relative: str) -> Image.Image:
    """Reads a local RGB image without allowing paths outside the data root."""
    root = root.resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Image outside data root")
    with Image.open(path) as image:
        return image.convert("RGB")
