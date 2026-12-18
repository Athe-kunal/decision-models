"""Adapters turn a source record into decisions sharing a single image."""

import abc
from collections.abc import Iterable
from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses
import re
from typing import Any

from decision_models.data import normalize
from decision_models.data import schema

Row = Mapping[str, Any]
Box = schema.Box
Examples = Iterable[schema.Example | None]


@dataclasses.dataclass(frozen=True)
class Adapter(abc.ABC):
    """Binds a source record to its image and emits shared Examples."""

    source: str
    group: str

    @staticmethod
    def image(row: Row) -> Any:
        """Returns a PIL image, encoded image dict or local relative path."""
        return row["image"]

    @abc.abstractmethod
    def decisions(self, row: Row) -> Examples:
        """Yields one example per question, or None for an invalid label."""

    def example(
        self,
        question: str,
        options: Sequence[str],
        gold: int,
        boxes: Sequence[Box] | None = None,
        evidence: str = "missing",
        parts: tuple[schema.Part, ...] = (),
        spans: tuple[schema.Span, ...] = (),
        *,
        context: Row | None = None,
    ) -> schema.Example | None:
        """Validates one question without dropping its siblings."""
        folded = set(map(normalize.visual_text, options))
        if not question.strip() or "" in folded or len(folded) != len(options):
            return None
        if type(gold) is not int:
            return None
        try:
            image = schema.ImageRef(
                f"images/{self.group}.png",
                tuple(boxes) if boxes is not None else None,
                evidence if boxes is not None else "missing",
                context or {},
            )
            return schema.Example(
                normalize.visual_key(self.group, question, options, parts),
                self.source,
                parts,
                question,
                tuple(options),
                gold,
                spans,
                group=self.group,
                image=image,
            )
        except ValueError:
            return None

    def _binary(
        self, question: str, answer: str, boxes: list[Box] | None = None
    ) -> Examples:
        label = answer.strip().rstrip(".").casefold()
        if label in ("yes", "no"):
            gold = int(label == "no")
            yield self.example(
                question, ("Yes", "No"), gold, boxes, "visual_cot"
            )


class Prepared(Adapter):
    """Local JSONL with optional normalized boxes, e.g. rendered tables."""

    def decisions(self, row: Row) -> Examples:
        """Reads the common interchange format."""
        boxes = row.get("boxes")
        yield self.example(
            row["question"],
            row["options"],
            row["gold"],
            None if boxes is None else [tuple(box) for box in boxes],
            row.get("evidence", "provided"),
            tuple(schema.Part(**p) for p in row.get("parts", ())),
            tuple(schema.Span(**s) for s in row.get("spans", ())),
        )


class Choices(Adapter):
    """ScienceQA-IMG and A-OKVQA have different gold fields."""

    def decisions(self, row: Row) -> Examples:
        """Keeps ScienceQA's hint; excludes solutions, lectures and answers."""
        gold = row["answer"] if "answer" in row else row["correct_choice_idx"]
        hint = (row.get("hint") or "").strip()
        parts = (schema.Part("Context", hint),) if hint else ()
        yield self.example(row["question"], row["choices"], gold, parts=parts)


class Grouped(Adapter):
    """Text-choice IconQA and AI2D from tasksource."""

    @staticmethod
    def image(row: Row) -> Any:
        """Expects one shared image."""
        (image,) = row["images"]
        return image

    def decisions(self, row: Row) -> Examples:
        """Expands each image group."""
        for qa in row["qa"]:
            yield self.example(qa["inputs"], qa["choices_list"], qa["labels"])


class Textbook(Grouped):
    """TextbookQA lettered questions from the Cauldron."""

    def decisions(self, row: Row) -> Examples:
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
                    yield self.example(
                        question.removeprefix("Question: "),
                        [value for _, value in pairs],
                        keys.index(match[1]),
                    )


class Figure(Adapter):
    """FigureQA grouped chart questions."""

    def decisions(self, row: Row) -> Examples:
        """Chart marks alone do not identify question-specific evidence."""
        for qa in row["qa"]:
            yield from self._binary(qa["question"], qa["answer"])


def _scale(box: Sequence[float], width: int, height: int) -> Box | None:
    """A pixel xyxy box clipped to the image, or None if nothing is left."""
    if width <= 0 or height <= 0:
        raise ValueError("Expected positive annotation dimensions")
    x, y, u, v = (
        min(max(c / s, 0.0), 1.0)
        for c, s in zip(box, (width, height, width, height), strict=True)
    )
    return (x, y, u, v) if x < u and y < v else None


class VisualCot(Adapter):
    """Visual7W and the binary subset of VSR."""

    def decisions(self, row: Row) -> Examples:
        """Adds the positive answer to Visual7W's three distractors."""
        scaled = (_scale(b, row["width"], row["height"]) for b in row["bboxs"])
        boxes = [box for box in scaled if box]
        if not boxes:
            return
        if "multiple_choices" in row:
            yield self.example(
                row["question"],
                [row["answer"], *row["multiple_choices"]],
                0,
                boxes,
                "visual_cot",
            )
        else:
            yield from self._binary(row["question"], row["answer"], boxes)


class GeoEvidence(Adapter):
    """Single-choice aerial questions without visible evidence overlays."""

    @staticmethod
    def image(row: Row) -> str:
        """Returns the unmarked full view."""
        return row["plain_file_name"]

    def decisions(self, row: Row) -> Examples:
        """Scales labels in original image coordinates."""
        if row["question_type"] == "single_choice":
            (key,) = row["answer_labels"]
            labels = [choice["label"] for choice in row["choices"]]
            box = _scale(row["bbox_original"], *row["original_size"])
            yield self.example(
                row["question"],
                [c["text"] for c in row["choices"]],
                labels.index(key),
                [box] if box else None,
                "geo",
            )


class Vcr(Adapter):
    """VCR answer selection with weak labels from rationale references."""

    def decisions(self, row: Row) -> Examples:
        """Preserves object order and resolves gold rationale references."""
        # Keep indices aligned with rationale references: None marks a
        # proposal that lies outside the image.
        regions = [
            _scale(b[:4], row["width"], row["height"]) for b in row["boxes"]
        ]
        context = {"objects": row["objects"], "regions": regions}
        for qa in row["annotations"]:
            rationale = qa["rationale_choice_tokens"][qa["rationale_label"]]
            ids = sorted({i for t in rationale for i in t["object_indices"]})
            boxes = [box for i in ids if (box := regions[i])]
            yield self.example(
                qa["question_text"],
                qa["answer_choice_texts"],
                qa["answer_label"],
                boxes or None,
                "rationale",
                context=context,
            )


class Geometry(Grouped):
    """Geometry3K with a separate answer string."""

    def decisions(self, row: Row) -> Examples:
        """Requires a unique match in the listed options."""
        question, sep, text = row["problem"].partition("Choices:")
        choices = [s.strip() for s in text.splitlines() if s.strip()]
        if sep and choices.count(row["answer"]) == 1:
            yield self.example(
                question.replace("<image>", "").strip(),
                choices,
                choices.index(row["answer"]),
            )


ADAPTERS: dict[str, type[Adapter]] = {
    "prepared": Prepared,
    "choices": Choices,
    "grouped": Grouped,
    "tqa": Textbook,
    "figureqa": Figure,
    "visual_cot": VisualCot,
    "geo": GeoEvidence,
    "vcr": Vcr,
    "geometry": Geometry,
}
