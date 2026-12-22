"""Offline checks for grounded and decision-only image sources."""

import collections
import dataclasses
import json
from pathlib import Path

from PIL import Image
import pytest
import torch

from decision_models.data import normalize
from decision_models.data import sampling
from decision_models.data import schema
from decision_models.data import storage
from decision_models.data.vision import adapters
from decision_models.data.vision import build
from decision_models.data.vision import open_image
from decision_models.data.vision import text_filter


def _one(cls, **row):
    (example,) = cls("a", "g").decisions(row)
    assert example and example.image
    return example


def test_adapters():
    for field in ("answer", "correct_choice_idx"):
        item = _one(
            adapters.Choices, question="Q", choices=["a", "b"], **{field: 1}
        )
        assert item.gold == 1 and item.image.boxes is None
    qa = dict(inputs="Q", choices_list=["a", "b"], labels=1)
    group = adapters.Grouped("a", "g")
    assert len(list(group.decisions({"qa": [qa, qa]}))) == 2
    prompt = "Question: Why?\nChoices:\nA. one\nB. two\nAnswer with the letter."
    item = _one(
        adapters.Textbook, texts=[dict(user=prompt, assistant="Answer: B")]
    )
    assert (item.question, item.options, item.gold) == (
        "Why?",
        ("one", "two"),
        1,
    )
    assert (
        _one(adapters.Figure, qa=[dict(question="Q", answer="No.")]).gold == 1
    )
    item = _one(
        adapters.Geometry, problem="<image>Q\nChoices:\n1\n2", answer="2"
    )
    assert item.gold == 1 and item.question == "Q"
    hinted = _one(
        adapters.Choices, question="Q", choices=["a", "b"], answer=0, hint="H"
    )
    assert hinted.parts == (schema.Part("Context", "H"),)


def test_boxes():
    box = [0, 5, 60, 50]
    expected = ((0, 0.1, 0.6, 1),)
    row = dict(question="Q", width=100, height=50, bboxs=[box])
    binary = _one(adapters.VisualCot, **row, answer="yes")
    assert binary.image.boxes == expected and binary.gold == 0
    cot = adapters.VisualCot("a", "g")
    assert not list(cot.decisions(row | {"answer": "cat"}))
    mc = _one(
        adapters.VisualCot,
        **row,
        answer="yes",
        multiple_choices=["b", "c", "d"],
    )
    assert mc.answer == "yes"
    aerial = dict(
        question="Q",
        question_type="single_choice",
        choices=[dict(label="A", text="one"), dict(label="B", text="two")],
        answer_labels=["B"],
        original_size=[100, 50],
        bbox_original=box,
        plain_file_name="plain.png",
    )
    item = _one(adapters.GeoEvidence, **aerial)
    assert item.image.boxes == expected and item.gold == 1
    geo = adapters.GeoEvidence("a", "g")
    assert geo.image(aerial) == "plain.png"
    aerial["question_type"] = "multiple_choice"
    assert not list(geo.decisions(aerial))
    qa = dict(
        question_text="Q",
        answer_choice_texts=["a", "b"],
        answer_label=0,
        rationale_label=1,
        rationale_choice_tokens=[[], [{"object_indices": [0, 0]}]],
    )
    vcr = _one(
        adapters.Vcr,
        **row,
        objects=["person"],
        annotations=[qa],
        boxes=[box + [0.99]],
    )
    assert vcr.image.boxes == expected and vcr.image.evidence == "rationale"
    # A box past the edge is clipped; one with no area drops only itself and
    # keeps later rationale references aligned.
    edge = _one(
        adapters.VisualCot, **row | {"bboxs": [[50, 0, 100.5, 60]]}, answer="no"
    )
    assert edge.image.boxes == ((0.5, 0, 1, 1),)
    qa = qa | {"rationale_choice_tokens": [[], [{"object_indices": [0, 1]}]]}
    vcr = _one(
        adapters.Vcr,
        **row,
        objects=["person", "dog"],
        annotations=[qa],
        boxes=[[10, 10, 10, 20, 0.9], box + [0.99]],
    )
    assert vcr.image.boxes == expected


def test_malformed_record_is_skipped(tmp_path):
    class Two(adapters.Adapter):
        def decisions(self, row):
            (key,) = row["keys"]
            yield self.example("Q", ("a", "b"), key)

    path = tmp_path / "quiz.jsonl"
    records = [dict(image="0.png", keys=[0, 1])]
    for i in range(20):
        Image.new("RGB", (4, 4), (i, 0, 0)).save(tmp_path / f"{i}.png")
        records.append(dict(image=f"{i}.png", keys=[i % 2]))
    path.write_text("".join(json.dumps(r) + "\n" for r in records))
    cfg = build.Build(
        str(tmp_path / "out"),
        {"q": build.Source("two", 1, path=str(path))},
        eval_fraction=0.5,
    )
    manifest = build.build(cfg, {"two": Two})
    assert manifest["dropped"]["malformed_records"] == 1


def test_capacity_and_conflicts():
    a = schema.Example(
        "x", "a", (), "Q", ("cat", "dog"), 0, image=schema.ImageRef("a.png")
    )
    b = dataclasses.replace(
        a.reordered([1, 0]),
        source="b",
        image=schema.ImageRef("a.png", ((0, 0, 1, 1),), "provided"),
    )
    key = normalize.visual_key
    assert key("g", "Q", a.options) == key("g", " q ", b.options)
    assert key("g", "Q", ["1", "-1"]) != key("g", "Q", ["1", "1"])
    counts = collections.Counter()
    assert build._deduplicate([a, b], counts) == [b]
    assert not build._deduplicate(
        [a, dataclasses.replace(b, gold=0), a], counts
    )
    assert counts == {"copies": 1, "conflicting": 3}
    pools = {
        "a": [a],
        "b": [dataclasses.replace(b, id=str(i)) for i in range(8)],
    }
    selected = sampling.weighted(pools, {"a": 0.9, "b": 0.1}, 6, 1)
    assert len({r.id for r in selected}) == 6 and a in selected


def _quiz(root, variants):
    path = root / "quiz.jsonl"
    with path.open("w") as f:
        for i in range(32):
            image = f"{i}.png"
            Image.new("RGB", (8, 5), (i, 0, 0)).save(root / image)
            for j, fields in enumerate(variants):
                row = dict(
                    image=image,
                    question=f"Q{j}",
                    options=["one", "two"],
                    gold=1,
                )
                print(json.dumps(row | fields), file=f)
    return str(path)


def test_build_round_trip(tmp_path):
    boxes = [None, [], [[0.1, 0, 1, 0.5]], [[0, 0, 2, 1]]]
    source = _quiz(tmp_path, [dict(boxes=b) for b in boxes])
    src = build.Source("prepared", 1, path=source)
    cfg = build.Build(
        str(tmp_path / "out"), {"a": src, "b": src}, eval_fraction=0.3
    )
    result = build.build(cfg)
    assert result["dropped"] == {"copies": 96, "invalid": 64}
    assert result["train_binary_answers"] == {
        name: {"two": n} for name, n in result["train"].items()
    }
    train = storage.load_examples(cfg.out, "train")
    held = storage.load_examples(cfg.out, "eval")
    assert len(train) + len(held) == 96
    assert not {r.group for r in train} & {r.group for r in held}
    assert all(r.answer == "two" for r in train + held)
    examples = {r.question: r.reordered([1, 0]).image for r in train}
    assert examples["Q0"] and examples["Q1"] and examples["Q2"]
    assert examples["Q0"].boxes is None and examples["Q1"].boxes == ()
    assert examples["Q2"].boxes == ((0.1, 0, 1, 0.5),)
    assert train[0].image
    assert open_image(train[0].image.path).size == (8, 5)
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
    kept = tmp_path / "keep"
    kept.write_text(train[1].id)
    cfg = dataclasses.replace(
        cfg,
        keep_ids=str(kept),
        exclude_groups="",
        require_boxes=False,
        out=str(tmp_path / "kept"),
    )
    result = build.build(cfg)
    assert [r.id for r in storage.load_examples(cfg.out, "train")] == [
        train[1].id
    ]
    assert len(storage.load_examples(cfg.out, "eval")) == len(held)
    assert result["dropped"]["filtered"] > 0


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
            yield self.example(row["prompt"], ("left", "right"), 0)

    def stream(repo, subset, *, revision, split, streaming, cache_dir):
        assert Path(cache_dir) == tmp_path / ".cache" / "datasets"
        assert (repo, subset, revision) == ("test/demo", "a", "abc")
        assert split == "train" and streaming
        for i in range(20):
            yield {
                "prompt": "Which side?",
                "image": Image.new("RGB", (10, 10), (i, 0, 0)),
            }

    monkeypatch.setenv("LLM_JEV_DATA", str(tmp_path))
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
    manifest = build.build(cfg, {"custom": Custom})
    assert manifest["train"] == {"demo": 3}
    assert manifest["eval"] == {"demo": 2}
    assert manifest["train_evidence"] == {"missing": 3}


def test_shared_schema_and_mixed_splits(tmp_path, example):
    text = tmp_path / "text"
    for split in ("train", "eval"):
        dataset = storage.to_dataset([dataclasses.replace(example, id=split)])
        assert "image" not in dataset.column_names
        storage.save(dataset, text / f"{split}.parquet")
    source = _quiz(
        tmp_path,
        [
            dict(
                parts=[dict(name="Fact", text="one")],
                spans=[dict(part=0, start=0, end=3)],
                boxes=[[0, 0, 1, 1]],
            )
        ],
    )
    cfg = build.Build(
        str(tmp_path / "mix"),
        {
            "text_pool": build.Source("text", 1, path=str(text)),
            "quiz": build.Source("prepared", 1, path=source),
        },
        train_rows=2,
        eval_fraction=0.4,
    )
    result = build.build(cfg)
    assert result["train"] == {example.source: 1, "quiz": 1}
    rows = storage.load_examples(cfg.out, "train")
    plain, combined = sorted(rows, key=lambda r: r.image is not None)
    assert plain == dataclasses.replace(example, id="train")
    assert plain.image is None
    assert "eval" in {r.id for r in storage.load_examples(cfg.out, "eval")}
    assert combined.parts == (schema.Part("Fact", "one"),)
    assert combined.spans == (schema.Span(0, 0, 3),)
    assert combined.image and combined.image.boxes == ((0, 0, 1, 1),)
    assert combined.reordered([1, 0]).image == combined.image
    for batch in ([plain, combined], [combined, plain]):
        assert [
            schema.Example.from_row(r) for r in storage.to_dataset(batch)
        ] == batch
    assert normalize.visual_key(
        "g", "Q", plain.options
    ) != normalize.visual_key("g", "Q", plain.options, combined.parts)


def test_text_answerable_needs_every_order():
    class Picks:
        """Prefers option "two"; with `first`, always picks option 0."""

        def __init__(self, first):
            self.first = first

        def score(self, examples):
            assert all(r.image is None for r in examples)
            return [
                torch.tensor(
                    [
                        float(i == 0 if self.first else o == "two")
                        for i, o in enumerate(r.options)
                    ]
                )
                for r in examples
            ]

    rows = [
        schema.Example(str(i), "a", (), "Q", ("one", "two", "three"), 1)
        for i in range(20)
    ]
    assert all(text_filter.text_answerable(Picks(False), rows, 3, seed=0))
    lucky = text_filter.text_answerable(Picks(True), rows, 3, seed=0, batch=7)
    assert sum(lucky) < len(rows)
