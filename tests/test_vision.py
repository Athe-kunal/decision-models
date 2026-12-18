"""Offline checks for grounded and decision-only image sources."""

import collections
import dataclasses
import json
from pathlib import Path

from PIL import Image
import pytest

from decision_models import config
from decision_models.data import schema
from decision_models.data import storage
from decision_models.data.vision import adapters
from decision_models.data.vision import build
from decision_models.data.vision import mix
from decision_models.training import vision


@pytest.mark.parametrize("name", ["starter", "grounded", "joint", "mixed"])
def test_configs(name):
    cfg = config.load(build.Build, f"configs/data/vision_{name}.yaml")
    assert sum(s.weight for s in cfg.sources.values()) == 100
    for source in cfg.sources.values():
        assert source.adapter == "text" or source.adapter in adapters.ADAPTERS
        assert source.path or len(source.revision) == 40


def test_adapters():
    row = dict(question="Q", choices=["a", "b"])
    for gold in [{"answer": 1}, {"correct_choice_idx": 1}]:
        (decision,) = adapters.Choices().decisions(row | gold)
        assert decision.gold == 1 and decision.boxes is None
    group = {"inputs": "Q", "choices_list": ["a", "b"], "labels": 1}
    assert len(list(adapters.Grouped().decisions({"qa": [group, group]}))) == 2
    entry = {
        "user": "Question: Why?\nChoices:\nA. one\nB. two\nAnswer with the letter.",
        "assistant": "Answer: B",
    }
    (decision,) = adapters.Textbook().decisions({"texts": [entry]})
    assert decision == adapters.Decision("Why?", ["one", "two"], 1)
    (figure,) = adapters.Figure().decisions(
        {"qa": [{"question": "Q", "answer": "No."}]}
    )
    assert figure.gold == 1
    (geometry,) = adapters.Geometry().decisions(
        {"problem": "<image>Q\nChoices:\n1\n2", "answer": "2"}
    )
    assert geometry.gold == 1 and geometry.question == "Q"


def test_boxes():
    row = dict(
        question="Q", answer="yes", width=100, height=50, bboxs=[[0, 5, 60, 50]]
    )
    (binary,) = adapters.VisualCot().decisions(row)
    assert binary.boxes == [(0, 0.1, 0.6, 1)] and binary.gold == 0
    assert not list(adapters.VisualCot().decisions(row | {"answer": "cat"}))
    (mc,) = adapters.VisualCot().decisions(
        row | {"multiple_choices": ["b", "c", "d"]}
    )
    assert mc.options[mc.gold] == "yes"
    geo = adapters.GeoEvidence()
    aerial = dict(
        question="Q",
        question_type="single_choice",
        choices=[dict(label="A", text="one"), dict(label="B", text="two")],
        answer_labels=["B"],
        original_size=[100, 50],
        bbox_original=[0, 5, 60, 50],
        plain_file_name="plain.png",
    )
    (item,) = geo.decisions(aerial)
    assert item.boxes == binary.boxes and item.gold == 1
    assert geo.image(aerial) == "plain.png"
    assert not list(
        geo.decisions(aerial | {"question_type": "multiple_choice"})
    )
    qa = dict(
        question_text="Q",
        answer_choice_texts=["a", "b"],
        answer_label=0,
        rationale_label=1,
        rationale_choice_tokens=[[], [{"object_indices": [0, 0]}]],
    )
    (vcr,) = adapters.Vcr().decisions(
        row | dict(annotations=[qa], boxes=[[0, 5, 60, 50, 0.99]])
    )
    assert vcr.boxes == binary.boxes and vcr.evidence == "rationale"


def test_capacity_and_conflicts():
    a = schema.Example(
        "x", "a", (), "Q", ("cat", "dog"), 0, image=schema.ImageRef("a.png")
    )
    b = dataclasses.replace(
        a.reordered([1, 0]),
        source="b",
        image=schema.ImageRef("a.png", ((0, 0, 1, 1),), "provided"),
    )
    assert mix.key("g", "Q", a.options) == mix.key("g", " q ", b.options)
    assert mix.key("g", "Q", ["1", "-1"]) != mix.key("g", "Q", ["1", "1"])
    counts = collections.Counter()
    assert mix.deduplicate([a, b], counts) == [b]
    assert not mix.deduplicate([a, dataclasses.replace(b, gold=0), a], counts)
    assert counts == {"copies": 1, "conflicting": 3}
    pools = {
        "a": [a],
        "b": [dataclasses.replace(b, id=str(i)) for i in range(8)],
    }
    selected = mix.sample(pools, {"a": 0.9, "b": 0.1}, 6, 1)
    assert len({r.id for r in selected}) == 6 and a in selected


def test_build_round_trip(tmp_path):
    records = []
    for i in range(32):
        path = tmp_path / f"{i}.png"
        Image.new("RGB", (8, 5), (i, 0, 0)).save(path)
        for j, boxes in enumerate(
            [None, [], [[0.1, 0, 1, 0.5]], [[0, 0, 2, 1]]]
        ):
            records.append(
                dict(
                    image=path.name,
                    question=f"Q{j}",
                    options=["one", "two"],
                    gold=1,
                    boxes=boxes,
                )
            )
    source = tmp_path / "rows.jsonl"
    source.write_text("".join(json.dumps(r) + "\n" for r in records))
    src = build.Source("prepared", 1, path=str(source))
    cfg = build.Build(
        str(tmp_path / "out"), {"a": src, "b": src}, eval_fraction=0.3
    )
    result = build.build(cfg)
    assert result["dropped"] == {"copies": 96, "invalid": 64}
    train = storage.load_examples(cfg.out, "train")
    held = storage.load_examples(cfg.out, "eval")
    assert len(train) + len(held) == 96
    assert not {r.group for r in train} & {r.group for r in held}
    assert all(r.answer == "two" for r in train + held)
    examples = {
        r.question: vision.load(r.reordered([1, 0]), cfg.out) for r in train
    }
    assert examples["Q0"] and examples["Q1"] and examples["Q2"]
    assert examples["Q0"].boxes is None and examples["Q1"].boxes == ()
    assert examples["Q2"].boxes == ((0.1, 0, 1, 0.5),)
    assert examples["Q2"].image.size == (8, 5)
    assert build.build(cfg) == result
    blocked = tmp_path / "deny"
    blocked.write_text(train[0].group)
    cfg = dataclasses.replace(
        cfg,
        require_boxes=True,
        exclude_groups=str(blocked),
        out=str(tmp_path / "stage"),
    )
    build.build(cfg)
    stage = storage.load_examples(cfg.out, "train")
    assert all(r.image and r.image.boxes for r in stage)
    assert {r.group for r in stage} == {r.group for r in train} - {
        train[0].group
    }


def test_invalid_source(tmp_path: Path):
    with pytest.raises(ValueError, match="Invalid source"):
        build.build(
            build.Build(
                str(tmp_path), {"bad": build.Source("prepared", -1, path="x")}
            )
        )


def test_custom_adapter_on_pinned_train_split(tmp_path, monkeypatch):
    class Custom(adapters.Adapter):
        def decisions(self, row):
            yield adapters.Decision(row["prompt"], ("left", "right"), 0)

    def stream(repo, subset, *, revision, split, streaming):
        assert (repo, subset, revision) == ("test/demo", "a", "abc")
        assert split == "train" and streaming
        for i in range(20):
            yield {
                "prompt": "Which side?",
                "image": Image.new("RGB", (10, 10), (i, 0, 0)),
            }

    monkeypatch.setattr(build.datasets, "load_dataset", stream)
    src = build.Source(
        "custom", 1, repo="test/demo", revision="abc", subset="a"
    )
    cfg = build.Build(
        str(tmp_path),
        {"demo": src},
        eval_fraction=0.5,
        train_rows=3,
        eval_per=2,
    )
    manifest = build.build(cfg, {"custom": Custom()})
    assert manifest["train"] == {"demo": 3}
    assert manifest["eval"] == {"demo": 2}
    assert manifest["train_evidence"] == {"missing": 3}


def test_shared_schema_and_mixed_splits(tmp_path, example):
    text = tmp_path / "text"
    for split in ("train", "eval"):
        dataset = storage.to_dataset([dataclasses.replace(example, id=split)])
        assert "image" not in dataset.column_names
        storage.save(dataset, text / f"{split}.parquet")
    source = tmp_path / "quiz.jsonl"
    records = []
    for i in range(24):
        image = f"{i}.png"
        Image.new("RGB", (4, 4), (0, i, 0)).save(tmp_path / image)
        records.append(
            dict(
                image=image,
                question="Q",
                options=["one", "two"],
                gold=0,
                parts=[dict(name="Fact", text="one")],
                spans=[dict(part=0, start=0, end=3)],
                boxes=[[0, 0, 1, 1]],
            )
        )
    source.write_text("".join(json.dumps(r) + "\n" for r in records))
    cfg = build.Build(
        str(tmp_path / "mix"),
        {
            "text_pool": build.Source("text", 1, path=str(text)),
            "quiz": build.Source("prepared", 1, path=str(source)),
        },
        train_rows=2,
        eval_fraction=0.4,
    )
    result = build.build(cfg)
    assert result["train"] == {example.source: 1, "quiz": 1}
    rows = storage.load_examples(cfg.out, "train")
    plain, combined = sorted(rows, key=lambda r: r.image is not None)
    assert plain == dataclasses.replace(example, id="train")
    assert vision.load(plain, cfg.out) is None
    assert "eval" in {r.id for r in storage.load_examples(cfg.out, "eval")}
    assert combined.parts == (schema.Part("Fact", "one"),)
    assert combined.spans == (schema.Span(0, 0, 3),)
    assert combined.image and combined.image.boxes == ((0, 0, 1, 1),)
    assert combined.reordered([1, 0]).image == combined.image
    for batch in ([plain, combined], [combined, plain]):
        assert [
            schema.Example.from_row(r) for r in storage.to_dataset(batch)
        ] == batch
    assert mix.key("g", "Q", plain.options) != mix.key(
        "g", "Q", plain.options, combined.parts
    )


def test_old_vision_metadata(example):
    legacy = dataclasses.replace(
        example,
        meta=dict(
            image="x.png",
            boxes=[],
            evidence="cells",
            context={},
            record=1,
            offset=0,
        ),
    )
    parsed = schema.Example.from_row(legacy.to_row())
    assert parsed.image == schema.ImageRef("x.png", (), "cells")
    assert parsed.meta == {"record": 1, "offset": 0}
    with pytest.raises(ValueError, match="xyxy"):
        schema.ImageRef("x.png", ((0, 0, -1, 1),))
