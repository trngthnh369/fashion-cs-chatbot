"""Shared inputs of the retrieval evaluations: knowledge, catalog, chunks, golden."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, time
from functools import cached_property
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from fashioncs.data.catalog import Catalog
from fashioncs.data.dataset import Dataset
from fashioncs.data.generate import generate
from fashioncs.eval.golden import (
    GoldenError,
    GoldenSet,
    build_corpus,
    build_golden,
    load_sources,
)
from fashioncs.knowledge.chunks import (
    Chunk,
    DocType,
    knowledge_chunks,
    pipeline_version,
    product_chunk,
)
from fashioncs.knowledge.normalize import Teencode, load_teencode
from fashioncs.knowledge.sources import KnowledgeBase, load_knowledge
from fashioncs.retrieval.catalog_docs import style_facts

GOLDEN_SOURCE = Path("eval/golden/source")
VN = ZoneInfo("Asia/Ho_Chi_Minh")
# Group -> split, fixed when the split was first drawn (2026-11-21, 0376f47).
SPLIT_ASSIGNMENT = "split-assignment.json"


@dataclass(frozen=True)
class EvalContext:
    knowledge: KnowledgeBase
    dataset: Dataset
    teencode: Teencode
    pipeline: str
    golden_dir: Path

    @cached_property
    def kb_chunks(self) -> list[Chunk]:
        return knowledge_chunks(self.knowledge, self.pipeline)

    @cached_property
    def product_chunks(self) -> list[Chunk]:
        tables = self.dataset.tables
        facts = style_facts(tables["styles"], tables["categories"], tables["variants"])
        # Inactive styles keep a doc, like the index: the live filter drops them.
        return [product_chunk(f, self.pipeline) for f in facts]

    @cached_property
    def styles(self) -> Mapping[str, Mapping[str, Any]]:
        return {s["style_code"]: s for s in self.dataset.tables["styles"]}

    @cached_property
    def golden(self) -> GoldenSet:
        docs = {c.clause_id: c.text for c in self.product_chunks}
        corpus = build_corpus(
            self.knowledge,
            {code: (bool(s["active"]), docs[code]) for code, s in self.styles.items()},
        )
        assignment = self.golden_dir.parent / SPLIT_ASSIGNMENT
        if not assignment.exists():
            raise GoldenError(f"{assignment}: missing; it pins each group's split")
        pinned = json.loads(assignment.read_text(encoding="utf-8"))
        return build_golden(load_sources(self.golden_dir), corpus, pinned)

    @cached_property
    def known_codes(self) -> frozenset[str]:
        return frozenset(self.styles)

    @cached_property
    def catalog(self) -> Catalog:
        return Catalog(self.dataset.tables)

    def passes_filters(
        self, style_code: str, filters: Mapping[str, Any] | None, as_of: date
    ) -> bool:
        """The SQL product filters, in memory (active styles only).

        ``max_price`` compares the price paid on ``as_of`` (noon, Vietnam time),
        promotions applied, no loyalty tier: what a guest is quoted.
        """
        style = self.styles[style_code]
        if not style["active"]:
            return False
        if not filters:
            return True
        variants = [
            v for v in self.dataset.tables["variants"] if v["style_code"] == style_code
        ]
        for key, value in filters.items():
            if value is None:
                continue
            if not self._passes(key, value, style, variants, as_of):
                return False
        return True

    def _passes(
        self,
        key: str,
        value: Any,
        style: Mapping[str, Any],
        variants: Sequence[Mapping[str, Any]],
        as_of: date,
    ) -> bool:
        match key:
            case "category":
                return bool(style["category_code"] == value)
            case "gender":
                return style["gender"] in (value, "unisex")
            case "color":
                return value in {x["color_code"] for x in variants}
            case "size":
                return value in {x["size"] for x in variants}
            case "occasion":
                return value in style["occasion_tags"]
            case "max_price":
                at = datetime.combine(as_of, time(12), tzinfo=VN)
                floor = self.catalog.paid_floor(style["style_code"], at)
                return floor is not None and floor <= value
        raise KeyError(f"unknown product filter {key!r}")


def load_context(root: Path = Path(".")) -> EvalContext:
    knowledge = load_knowledge(root / "knowledge")
    teencode_path = root / "knowledge" / "teencode.yaml"
    return EvalContext(
        knowledge=knowledge,
        dataset=generate(knowledge),
        teencode=load_teencode(teencode_path),
        pipeline=pipeline_version(teencode_path),
        golden_dir=root / GOLDEN_SOURCE,
    )


ROUTE_DOC_TYPES: dict[str, frozenset[DocType]] = {
    "policy_faq": frozenset(
        {DocType.POLICY, DocType.FAQ, DocType.SIZE_GUIDE, DocType.CARE_GUIDE}
    ),
    "policy": frozenset({DocType.POLICY}),
    "product": frozenset({DocType.PRODUCT}),
}
