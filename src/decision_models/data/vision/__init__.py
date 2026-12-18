"""Single-image decisions with optional spatial evidence."""

from pathlib import Path

from PIL import Image


def resolve(root: Path, relative: str) -> Path:
    """The absolute path of `relative`, refusing paths outside `root`."""
    root = root.resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Image outside data root")
    return path


def open_image(path: str | Path) -> Image.Image:
    """Reads a local image as RGB."""
    with Image.open(path) as image:
        return image.convert("RGB")
