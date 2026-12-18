"""Adapters turn a source record into decisions sharing a single image."""

import abc
from collections.abc import Iterable
from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses
import re
from typing import Any

from decision_models.data import schema

Row = Mapping[str, Any]
Box = schema.Box


@dataclasses.dataclass(frozen=True)
class Decision:
    """One question with zero-based gold and optional normalized xyxy boxes.

    None means unannotated. An empty sequence explicitly labels no evidence.
    """

    question: str
    options: Sequence[str]
    gold: int
    boxes: Sequence[Box] | None = None
    evidence: str = "missing"
    parts: tuple[schema.Part, ...] = ()
    spans: tuple[schema.Span, ...] = ()


class Adapter(abc.ABC):
    """Converts one image record without performing any training I/O."""

    def image(self, row: Row) -> Any:
        """Returns a PIL image, encoded image dict or local relative path."""
        return row["image"]

    def context(self, row: Row) -> dict[str, Any]:
        """Returns image-level references available without the gold label."""
        return {}

    @abc.abstractmethod
    def decisions(self, row: Row) -> Iterable[Decision]:
        """Yields eligible decisions, excluding hints that disclose gold."""


class Prepared(Adapter):
    """Local JSONL with optional normalized boxes, e.g. rendered tables."""

    def decisions(self, row: Row) -> Iterable[Decision]:
        """Reads the common interchange format."""
        boxes = row.get("boxes")
        yield Decision(
            row["question"],
            row["options"],
            row["gold"],
            boxes,
            row.get("evidence", "provided") if boxes is not None else "missing",
            tuple(schema.Part(**p) for p in row.get("parts", ())),
            tuple(schema.Span(**s) for s in row.get("spans", ())),
        )


class Choices(Adapter):
    """ScienceQA-IMG and A-OKVQA have different gold fields."""

    def decisions(self, row: Row) -> Iterable[Decision]:
        """Excludes solutions, lectures and direct answers."""
        gold = row["answer"] if "answer" in row else row["correct_choice_idx"]
        yield Decision(row["question"], row["choices"], gold)


class Grouped(Adapter):
    """Text-choice IconQA and AI2D from tasksource."""

    def image(self, row: Row) -> Any:
        """Expects one shared image."""
        (image,) = row["images"]
        return image

    def decisions(self, row: Row) -> Iterable[Decision]:
        """Expands each image group."""
        for qa in row["qa"]:
            yield Decision(qa["inputs"], qa["choices_list"], qa["labels"])


class Textbook(Grouped):
    """TextbookQA lettered questions from the Cauldron."""

    def decisions(self, row: Row) -> Iterable[Decision]:
        """Maps the answer letter before any option shuffling."""
        for item in row["texts"]:
            question, sep, choices = item["user"].partition("\nChoices:\n")
            match = re.fullmatch(
                r"Answer: ([A-Z])\.?", item["assistant"].strip()
            )
            if sep and match:
                pairs = re.findall(r"^([A-Z])\. (.+)$", choices, re.M)
                keys = [key for key, _ in pairs]
                if keys.count(match[1]) == 1:
                    yield Decision(
                        question.removeprefix("Question: "),
                        [value for _, value in pairs],
                        keys.index(match[1]),
                    )


def _binary(
    question: str, answer: str, boxes: list[Box] | None = None
) -> Iterable[Decision]:
    label = answer.strip().rstrip(".").casefold()
    if label in ("yes", "no"):
        yield Decision(
            question,
            ("Yes", "No"),
            int(label == "no"),
            boxes,
            "visual_cot" if boxes else "missing",
        )


class Figure(Adapter):
    """FigureQA grouped chart questions."""

    def decisions(self, row: Row) -> Iterable[Decision]:
        """Chart marks alone do not identify question-specific evidence."""
        for qa in row["qa"]:
            yield from _binary(qa["question"], qa["answer"])


def _scale(
    boxes: Iterable[Sequence[float]], width: int, height: int
) -> list[Box]:
    if width <= 0 or height <= 0:
        raise ValueError("Expected positive annotation dimensions")
    return [
        (x / width, y / height, u / width, v / height) for x, y, u, v in boxes
    ]


class VisualCot(Adapter):
    """Visual7W and the binary subset of VSR."""

    def decisions(self, row: Row) -> Iterable[Decision]:
        """Adds the positive answer to Visual7W's three distractors."""
        boxes = _scale(row["bboxs"], row["width"], row["height"])
        if not boxes:
            return
        if "multiple_choices" in row:
            yield Decision(
                row["question"],
                [row["answer"], *row["multiple_choices"]],
                0,
                boxes,
                "visual_cot",
            )
        else:
            yield from _binary(row["question"], row["answer"], boxes)


class GeoEvidence(Adapter):
    """Single-choice aerial questions without visible evidence overlays."""

    def image(self, row: Row) -> str:
        """Returns the unmarked full view."""
        return row["plain_file_name"]

    def decisions(self, row: Row) -> Iterable[Decision]:
        """Scales labels in original image coordinates."""
        if row["question_type"] == "single_choice":
            (key,) = row["answer_labels"]
            labels = [choice["label"] for choice in row["choices"]]
            yield Decision(
                row["question"],
                [c["text"] for c in row["choices"]],
                labels.index(key),
                _scale([row["bbox_original"]], *row["original_size"]),
                "geo",
            )


class Vcr(Adapter):
    """VCR answer selection with weak labels from rationale references."""

    def context(self, row: Row) -> dict[str, Any]:
        """Preserves all proposals in object index order for e.g. [person2]."""
        return {
            "objects": row["objects"],
            "regions": _scale(
                [b[:4] for b in row["boxes"]], row["width"], row["height"]
            ),
        }

    def decisions(self, row: Row) -> Iterable[Decision]:
        """Resolves object references from the correct rationale."""
        for qa in row["annotations"]:
            rationale = qa["rationale_choice_tokens"][qa["rationale_label"]]
            ids = sorted({i for t in rationale for i in t["object_indices"]})
            boxes = _scale(
                [row["boxes"][i][:4] for i in ids], row["width"], row["height"]
            )
            yield Decision(
                qa["question_text"],
                qa["answer_choice_texts"],
                qa["answer_label"],
                boxes or None,
                "rationale" if boxes else "missing",
            )


class Geometry(Grouped):
    """Geometry3K with a separate answer string."""

    def decisions(self, row: Row) -> Iterable[Decision]:
        """Requires a unique match in the listed options."""
        question, sep, text = row["problem"].partition("Choices:")
        choices = [s.strip() for s in text.splitlines() if s.strip()]
        if sep and choices.count(row["answer"]) == 1:
            yield Decision(
                question.replace("<image>", "").strip(),
                choices,
                choices.index(row["answer"]),
            )


ADAPTERS: dict[str, Adapter] = {
    "prepared": Prepared(),
    "choices": Choices(),
    "grouped": Grouped(),
    "tqa": Textbook(),
    "figureqa": Figure(),
    "visual_cot": VisualCot(),
    "geo": GeoEvidence(),
    "vcr": Vcr(),
    "geometry": Geometry(),
}
