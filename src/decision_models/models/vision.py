"""Fixed-resolution SigLIP 2 patches and option-conditioned box queries."""

from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn

from decision_models import config


class Vision(nn.Module):
    """Projects image patches into the MLM and reads evidence after fusion."""

    def __init__(
        self,
        cfg: config.VisionConfig,
        width: int,
        checkpoint: Path | None = None,
    ) -> None:
        super().__init__()
        from transformers import SiglipVisionConfig
        from transformers import SiglipVisionModel

        if cfg.queries < 1 or cfg.box_weight < 0 or cfg.lr <= 0:
            raise ValueError(
                "Invalid vision queries, loss weight or learning rate"
            )
        # Fixed-grid SigLIP 2 checkpoints use the SigLIP vision model type.
        source = str(checkpoint) if checkpoint else cfg.id
        revision = "main" if checkpoint else cfg.revision or "main"
        spec = SiglipVisionConfig.from_pretrained(source, revision=revision)
        spec.vision_use_head = False
        self.cfg = cfg
        if not isinstance(spec.image_size, int) or not isinstance(
            spec.patch_size, int
        ):
            raise ValueError("Expected a square fixed-resolution SigLIP grid")
        self.size = spec.image_size
        self.tokens = (self.size // spec.patch_size) ** 2
        if cfg.pretrained and not checkpoint:
            self.tower = SiglipVisionModel.from_pretrained(
                source, config=spec, revision=revision, dtype=torch.float32
            )
        else:
            self.tower = SiglipVisionModel(spec)
        norm = nn.LayerNorm(width)
        nn.init.constant_(norm.weight, 0.02)
        self.project = nn.Sequential(nn.Linear(spec.hidden_size, width), norm)
        self.queries = nn.Parameter(torch.randn(cfg.queries, width) * 0.02)
        self.attend = nn.MultiheadAttention(width, 4, batch_first=True)
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 5))
        if checkpoint:
            self.load_state_dict(
                torch.load(
                    checkpoint / "weights.pt",
                    map_location="cpu",
                    weights_only=True,
                )
            )

    def save(self, path: Path) -> None:
        """Saves the tower config and all visual weights for offline reload."""
        self.tower.config.save_pretrained(path)
        torch.save(self.state_dict(), path / "weights.pt")

    def pixels(self, image: Image.Image) -> torch.Tensor:
        """SigLIP 2 full-frame resize preserves normalized xyxy coordinates."""
        resized = image.resize(
            (self.size, self.size), Image.Resampling.BILINEAR
        )
        rgb = torch.from_numpy(np.array(resized)).permute(2, 0, 1).unsqueeze(0)
        return (rgb.to(self.queries.device).float() / 127.5 - 1).to(
            self.queries.dtype
        )

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        """Returns [1, patches, hidden] without pooling."""
        return self.project(self.tower(pixel_values=pixels).last_hidden_state)

    def predict(
        self, patches: torch.Tensor, answer: torch.Tensor
    ) -> torch.Tensor:
        """Queries contextual image patches with one option's mask state."""
        query = self.queries + answer
        features, _ = self.attend(query, patches, patches, need_weights=False)
        raw = self.head(query + features).float()
        start, fraction = raw[:, :4].sigmoid().chunk(2, dim=-1)
        end = start + (1 - start) * fraction
        return torch.cat([start, end, raw[:, 4:]], dim=-1)
