"""Fixed-resolution SigLIP 2 patches and option-conditioned box queries."""

from pathlib import Path
from typing import NamedTuple

import numpy as np
from PIL import Image
import torch
from torch import nn

from decision_models import config
from decision_models.data import schema
from decision_models.data.vision import open_image
from decision_models.losses import boxes
from decision_models.models import base


class Prefix(NamedTuple):
    """Projected patches [1, P, width] and how they attend to each other."""

    patches: torch.Tensor
    bidirectional: bool


class Vision(nn.Module):
    """Projects image patches and reads evidence after fusion."""

    def __init__(
        self,
        cfg: config.VisionConfig,
        width: int,
        checkpoint: Path | None = None,
    ) -> None:
        super().__init__()
        from transformers import SiglipVisionConfig
        from transformers import SiglipVisionModel

        if (
            cfg.queries < 1
            or cfg.box_weight < 0
            or cfg.lr <= 0
            or cfg.head_lr <= 0
            or cfg.pool < 1
        ):
            raise ValueError(
                "Invalid vision queries, loss weight, learning rates or pool"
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
        self.grid = self.size // spec.patch_size
        if self.grid % cfg.pool:
            raise ValueError(f"vision.pool must divide the {self.grid} grid")
        self.tokens = (self.grid // cfg.pool) ** 2
        if cfg.pretrained and not checkpoint:
            self.tower = SiglipVisionModel.from_pretrained(
                source, config=spec, revision=revision, dtype=torch.float32
            )
        else:
            self.tower = SiglipVisionModel(spec)
        self.tower.requires_grad_(not cfg.freeze_tower)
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

    def checkpoint(self) -> None:
        """Recomputes tower activations in the backward pass when it trains."""
        if not self.cfg.freeze_tower:
            self.tower.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )

    def groups(self, params: list[nn.Parameter]) -> list[dict]:
        """Optimizer groups of `params` in this module: tower, then new layers.

        The new layers start from random weights and need a higher rate than
        the pretrained tower. Empty groups (a frozen tower) are left out.
        """
        tower = set(self.tower.parameters())
        mine = set(self.parameters())
        split = [
            ([p for p in params if p in tower], self.cfg.lr),
            (
                [p for p in params if p in mine and p not in tower],
                self.cfg.head_lr,
            ),
        ]
        return [{"params": ps, "lr": lr} for ps, lr in split if ps]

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
        """Returns [1, tokens, hidden]: patches, pooled by vision.pool."""
        patches = self.tower(pixel_values=pixels).last_hidden_state
        if self.cfg.pool > 1:
            grid = patches.unflatten(1, (self.grid, self.grid)).permute(
                0, 3, 1, 2
            )
            pooled = nn.functional.avg_pool2d(grid, self.cfg.pool)
            patches = pooled.flatten(2).transpose(1, 2)
        return self.project(patches)

    def prefix(self, pixels: torch.Tensor) -> Prefix:
        """The decoder's image prefix, carrying its attention mode."""
        return Prefix(
            self(pixels), self.cfg.prefix_attention == "bidirectional"
        )

    def predict(
        self, patches: torch.Tensor, answer: torch.Tensor
    ) -> torch.Tensor:
        """Queries contextual patches with the mask or answer suffix state.

        The answer state is read, not trained, by the box loss: its gradient
        would otherwise move the option scores, which then saturate.
        """
        query = self.queries + answer.detach().to(self.queries.dtype)
        patches = patches.to(query.dtype)
        features, _ = self.attend(query, patches, patches, need_weights=False)
        raw = self.head(query + features).float()
        start, fraction = raw[:, :4].sigmoid().chunk(2, dim=-1)
        end = start + (1 - start) * fraction
        return torch.cat([start, end, raw[:, 4:]], dim=-1)

    def read(self, image: schema.ImageRef) -> torch.Tensor:
        """Decodes one image (paths are resolved when a split is loaded)."""
        return self.pixels(open_image(image.path))

    def objective(
        self,
        decision: torch.Tensor,
        logs: dict[str, torch.Tensor],
        image: schema.ImageRef | None,
        predictions: torch.Tensor | None,
    ) -> base.LossOutput:
        """Combines decision and optional region losses for either backbone."""
        spatial = decision.new_zeros(())
        if predictions is not None:
            assert image is not None and image.boxes is not None
            target = torch.as_tensor(
                image.boxes, device=decision.device, dtype=torch.float32
            ).reshape(-1, 4)
            spatial = boxes.loss(predictions, target)
        value = decision + self.cfg.box_weight * spatial
        logs.update(
            loss=value.detach(),
            decision_loss=decision.detach(),
            box_loss=spatial.detach(),
            box_supervised=decision.new_tensor(float(predictions is not None)),
        )
        return base.LossOutput(value, logs)


def regions(pred: torch.Tensor) -> torch.Tensor:
    """Returns normalized corners and objectness probabilities."""
    return torch.cat((pred[:, :4], pred[:, 4:].sigmoid()), dim=1)
