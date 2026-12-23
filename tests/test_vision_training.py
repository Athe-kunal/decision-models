"""Offline UltraBERT and Qwen3 training with tiny SigLIP 2 towers."""

import dataclasses
import random

from omegaconf import OmegaConf
from PIL import Image
import pytest
from tokenizers import decoders
import torch
import transformers

from decision_models import config
from decision_models.data import schema
from decision_models.data import storage
from decision_models.losses import boxes
from decision_models.models import decoder
from decision_models.models import encoder
from decision_models.models import vision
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
    # Rows as training reads them: image paths resolved against tmp_path.
    return run, raw, storage.load_examples(str(tmp_path), "eval")


def test_mixed_gradients(mixed):
    cfg, _, rows = mixed
    model = train_encoder.build(cfg, torch.device("cpu"))
    _check_gradients(model, rows, model.unwrapped.model)


def test_frozen_lm_trains_only_vision(mixed):
    cfg, _, rows = mixed
    cfg.model.freeze_lm = True
    model = train_encoder.build(cfg, torch.device("cpu"))
    model.train()
    assert not any(p.requires_grad for p in model.unwrapped.model.parameters())
    model.loss(rows[1], random.Random(5)).loss.backward()
    grad = model.vision.project[0].weight.grad
    assert grad is not None and grad.abs().sum() > 0


def _check_gradients(model, rows, language):
    model.train()
    tower = model.vision
    assert tower
    assert model.num_tokens(rows[1]) == model.num_tokens(rows[0]) + 16
    for i, row in enumerate(rows):
        model.network.zero_grad(set_to_none=True)
        out = model.loss(row, random.Random(5))
        assert torch.isfinite(out.loss)
        assert out.logs["box_supervised"] == int(i >= 2)
        if isinstance(model, decoder.TrieDecoder):
            assert out.logs["tree"] > 0
        torch.testing.assert_close(
            out.loss.detach(),
            out.logs["decision_loss"]
            + tower.cfg.box_weight * out.logs["box_loss"],
        )
        out.loss.backward()
        assert any(
            p.grad is not None and p.grad.abs().sum() > 0
            for p in language.parameters()
        )
        assert (tower.queries.grad is not None) == (i >= 2)
        assert (tower.project[0].weight.grad is not None) == (i > 0)
        if i:
            assert any(
                p.grad is not None and p.grad.abs().sum() > 0
                for p in tower.tower.parameters()
            ) == (not tower.cfg.freeze_tower)
    model.network.zero_grad(set_to_none=True)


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


def test_box_loss_reads_the_answer_without_training_it(mixed):
    cfg, _, _ = mixed
    tower = vision.Vision(cfg.vision, 32)
    answer = torch.randn(32, requires_grad=True)
    tower.predict(torch.randn(4, 32), answer).sum().backward()
    assert answer.grad is None
    assert tower.queries.grad is not None


@pytest.mark.parametrize("frozen", [False, True])
def test_vision_groups(mixed, frozen):
    cfg, _, _ = mixed
    settings = dataclasses.replace(
        cfg.vision, lr=1e-5, head_lr=1e-3, freeze_tower=frozen
    )
    tower = vision.Vision(settings, 32)
    params = [p for p in tower.parameters() if p.requires_grad]
    groups = tower.groups(params)
    assert [g["lr"] for g in groups] == ([1e-3] if frozen else [1e-5, 1e-3])
    assert sum(len(g["params"]) for g in groups) == len(params)
    assert any(p is tower.queries for p in groups[-1]["params"])
    trains = any(p.requires_grad for p in tower.tower.parameters())
    assert trains == (not frozen)


def test_pool_averages_neighbouring_patches(mixed):
    cfg, _, _ = mixed
    tower = vision.Vision(dataclasses.replace(cfg.vision, pool=2), 32)
    assert (tower.grid, tower.tokens) == (4, 4)
    tower.project = torch.nn.Identity()  # ty: ignore[invalid-assignment]
    pixels = torch.randn(1, 3, 16, 16)
    patches = tower.tower(pixel_values=pixels).last_hidden_state
    corner = patches[0, [0, 1, 4, 5]].mean(0)  # top-left 2x2 of the 4x4 grid
    torch.testing.assert_close(tower(pixels)[0, 0], corner)
    with pytest.raises(ValueError, match="divide"):
        vision.Vision(dataclasses.replace(cfg.vision, pool=3), 32)


def test_matching():
    targets = torch.tensor([[0.0, 0.0, 0.3, 0.3], [0.5, 0.4, 1.0, 1.0]])
    pred = torch.cat([targets, torch.ones(2, 1)], dim=1)
    torch.testing.assert_close(
        boxes.loss(pred, targets), boxes.loss(pred, targets.flip(0))
    )
    assert boxes.loss(pred, targets) < boxes.loss(pred, targets[:0])


@pytest.mark.parametrize("mode", ["lora", "full"])
def test_qwen_mixed_training(mixed, decoder_dir, mode):
    enc, _, rows = mixed
    raw = config.merge(
        config.DecoderTrainConfig,
        "configs/train/qwen3_siglip2.yaml",
        [
            f"model.id={decoder_dir}",
            f"model.finetune={mode}",
            f"vision.id={enc.vision.id}",
            "vision.pretrained=false",  # the tiny tower has no weights
            "vision.queries=3",
            "vision.box_weight=0.5",
            f"data.source={enc.data.source}",
            "data.gen_per=0",
            "run.mixed_precision='no'",
            "optim.batch_size=4",
            f"run.out={enc.run.out}",
        ],
    )
    cfg = OmegaConf.to_object(raw)
    assert isinstance(cfg, config.DecoderTrainConfig)
    model = decoder.TrieDecoder.for_training(cfg, torch.device("cpu"))
    _check_gradients(model, rows, model.unwrapped)
    trainer.launch(cfg, raw, lambda device: model)
    loaded = decoder.TrieDecoder.for_inference(
        cfg.run.out, device="cpu", merge=False
    )
    scores = loaded.score(rows)
    assert not torch.equal(scores[0], scores[1])
    pred, regions = loaded.predict_boxes(dataclasses.replace(rows[-1], gold=1))
    torch.testing.assert_close(pred, scores[1])
    assert regions.shape == (3, 5)
    assert torch.isfinite(regions).all()
    torch.testing.assert_close(loaded.predict_boxes(rows[-1]), (pred, regions))
    # Preserve contiguous characters for Transformers' stop-string matcher.
    loaded.tokenizer.backend_tokenizer.decoder = decoders.Fuse()
    assert loaded.generate_answer(rows[1]) is not None


def test_prefix_mask_is_bidirectional_only_over_patches():
    pad = torch.tensor([[1, 1, 1, 0, 1, 1]])  # 3 patches, 1 pad, 2 text
    mask = decoder._prefix_mask(pad, 3)[0, 0]
    assert mask[:3, :3].all()  # patches see every patch
    assert not mask[:3, 3:].any()  # but no text
    causal = torch.ones(6, 6, dtype=torch.bool).tril() & pad.bool()
    torch.testing.assert_close(mask[3:], causal[3:])  # text is unchanged


@pytest.mark.parametrize("bidirectional", [False, True])
def test_patches_see_later_patches_only_when_bidirectional(
    decoder_dir, bidirectional
):
    lm = decoder.load_base(str(decoder_dir), torch.float32).eval()
    width = lm.config.hidden_size
    patches = torch.randn(1, 4, width)
    ids = torch.tensor([[5, 6]])

    def first_patch(p):
        prefix = vision.Prefix(p, bidirectional)
        inputs, mask = decoder._inputs(lm, ids, torch.ones_like(ids), prefix)
        hidden = lm.model(
            **inputs, position_ids=torch.arange(mask.size(1))[None]
        ).last_hidden_state
        return hidden[0, 0]

    changed = patches.clone()
    changed[0, -1] += 1  # only the last patch differs
    moved = not torch.allclose(first_patch(patches), first_patch(changed))
    assert moved == bidirectional


def test_greedy_answer_matches_generate(decoder_dir, example):
    model = decoder.TrieDecoder.for_inference(str(decoder_dir), device="cpu")
    tok = model.tokenizer
    prompt = decoder.prompt_ids(example, tok)
    longest = max(map(len, decoder.candidates(tok, len(example.options))[0]))
    ids = model.unwrapped.generate(  # ty: ignore[not-callable]
        torch.tensor([prompt]),
        max_new_tokens=longest,
        do_sample=False,
        eos_token_id=tok.eos_token_id,
        pad_token_id=tok.pad_token_id,
    )[0, len(prompt) :].tolist()
    kept: list[int] = []  # generate's own stop strings need a real vocab
    for t in ids:
        if t == tok.eos_token_id:
            break
        kept.append(t)
        if "]" in tok.decode(kept):
            break
    expected = tok.decode(kept)
    assert model.generate_answer(example)[0] == expected
