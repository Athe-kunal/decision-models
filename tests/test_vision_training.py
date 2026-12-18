"""Tiny offline UltraBERT and fixed-grid SigLIP 2 training."""

import dataclasses
import random

from omegaconf import OmegaConf
from PIL import Image
import pytest
import torch
import transformers

from decision_models import config
from decision_models.data import schema
from decision_models.data import storage
from decision_models.losses import boxes
from decision_models.models import encoder
from decision_models.training import encoder as train_encoder
from decision_models.training import trainer


@pytest.fixture
def mixed(tmp_path, encoder_dir, example):
    text = tmp_path / "text"
    tok = transformers.AutoTokenizer.from_pretrained(encoder_dir)
    assert tok is not None
    tok.save_pretrained(text)
    cfg = transformers.UltrabertConfig(
        vocab_size=len(tok),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=3,
        num_attention_heads=2,
        prediction_head_size=32,
    )
    transformers.UltrabertForMaskedLM(cfg).save_pretrained(text)
    tower = tmp_path / "tower"
    spec = transformers.SiglipVisionConfig(
        hidden_size=32,
        intermediate_size=64,
        num_attention_heads=2,
        num_hidden_layers=1,
        image_size=16,
        patch_size=4,
    )
    spec.save_pretrained(tower)
    Image.new("RGB", (18, 10), "red").save(tmp_path / "test.png")

    def image(label):
        ref = schema.ImageRef("test.png", label)
        return dataclasses.replace(example, id=f"img:{label}", image=ref)

    rows = [
        example,
        image(None),
        image(()),
        image(((0.0, 0.0, 0.2, 0.3), (0.6, 0.6, 0.9, 0.9))),
    ]
    for part in ("train", "eval"):
        storage.save(storage.to_dataset(rows), tmp_path / f"{part}.parquet")
    raw = config.merge(
        config.EncoderTrainConfig,
        None,
        [
            f"model.id={text}",
            "model.attention=sdpa",
            f"vision.id={tower}",
            "vision.queries=3",
            f"data.source={tmp_path}",
            f"run.out={tmp_path}/out",
            "run.mixed_precision='no'",
            "format.yes_token=Y",
            "format.no_token=N",
            "optim.loss=sigmoid_norm",
            "optim.batch_size=4",
            "run.epochs=2",
            "run.eval_every=1",
        ],
    )
    run = OmegaConf.to_object(raw)
    assert isinstance(run, config.EncoderTrainConfig)
    return run, raw, rows


def test_mixed_gradients(mixed):
    cfg, _, rows = mixed
    model = train_encoder.build(cfg, torch.device("cpu"))
    model.train()
    branch = model.unwrapped.vision
    assert branch
    assert model.num_tokens(rows[1]) == model.num_tokens(rows[0]) + 16
    for i, row in enumerate(rows):
        model.network.zero_grad(set_to_none=True)
        output = model.loss(row, random.Random(3))
        assert torch.isfinite(output.loss)
        output.loss.backward()
        assert output.logs["box_supervised"].item() == int(i >= 2)
        assert (branch.queries.grad is not None) == (i >= 2)
        assert (branch.project[0].weight.grad is not None) == (i > 0)
        if i:
            assert any(
                p.grad is not None and p.grad.abs().sum() > 0
                for p in branch.tower.parameters()
            )
        assert any(
            p.grad is not None for p in model.unwrapped.model.parameters()
        )


def test_mixed_trainer(mixed):
    cfg, raw, rows = mixed
    trained = []

    def build(device):
        model = train_encoder.build(cfg, device)
        trained.append(model)
        return model

    trainer.launch(cfg, raw, build)
    model = encoder.MaskedEncoder.from_run(cfg.run.out, "cpu")
    scores = model.score(rows)
    assert not torch.equal(scores[0], scores[1])
    for other in scores[2:]:
        torch.testing.assert_close(other, scores[1])
    pred, regions = model.predict_boxes(rows[-1])
    torch.testing.assert_close(pred, scores[-1])
    trained[0].eval()
    before = trained[0].predict_boxes(rows[-1])
    torch.testing.assert_close(before, (pred, regions))
    assert regions.shape == (3, 5)
    assert ((regions >= 0) & (regions <= 1)).all()
    assert (regions[:, :2] < regions[:, 2:4]).all()
    swapped = dataclasses.replace(rows[-1], gold=1)
    again, boxes_again = model.predict_boxes(swapped)
    torch.testing.assert_close(pred, again)
    torch.testing.assert_close(regions, boxes_again)


def test_pretrained_tower(mixed):
    cfg, _, _ = mixed
    cfg.vision.pretrained = True
    spec = transformers.SiglipVisionConfig.from_pretrained(cfg.vision.id)
    # Model the combined text+vision Hub checkpoint, including its prefixes.
    text = transformers.SiglipTextConfig(
        hidden_size=32,
        intermediate_size=64,
        num_attention_heads=2,
        num_hidden_layers=1,
        vocab_size=100,
    )
    saved = transformers.SiglipModel(
        transformers.SiglipConfig(
            vision_config=spec.to_dict(), text_config=text.to_dict()
        )
    )
    saved.save_pretrained(cfg.vision.id)
    model = train_encoder.build(cfg, torch.device("cpu"))
    branch = model.unwrapped.vision
    assert branch
    torch.testing.assert_close(
        next(saved.vision_model.parameters()), next(branch.tower.parameters())
    )


def test_matching():
    targets = torch.tensor([[0.0, 0.0, 0.3, 0.3], [0.5, 0.4, 1.0, 1.0]])
    pred = torch.cat([targets, torch.ones(2, 1)], dim=1)
    torch.testing.assert_close(
        boxes.loss(pred, targets), boxes.loss(pred, targets.flip(0))
    )
    assert boxes.loss(pred, targets) < boxes.loss(pred, targets[:0])
