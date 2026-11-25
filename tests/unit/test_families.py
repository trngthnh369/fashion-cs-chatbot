"""The Tier 2 coverage set (Phase 7.5): families, variants, the loader's rules."""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from fashioncs.config import PROJECT_ROOT
from fashioncs.eval.families import (
    Family,
    counts,
    coverage_set,
    load_families,
    opening_seed,
)
from fashioncs.eval.report import target_of
from fashioncs.eval.styles import seeded, transform
from fashioncs.knowledge.normalize import load_teencode

ROOT = PROJECT_ROOT / "eval" / "families"
TEENCODE = load_teencode(PROJECT_ROOT / "knowledge" / "teencode.yaml")
SET = coverage_set(ROOT, TEENCODE)
# Not built yet: they keep their basis's gold and fail honestly (matrix 9, 23).
NOT_BUILT = {"product-price-dispute", "smalltalk-repeated-off-topic"}


def _family(**over: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "id": "unit-family",
        "journey": "policy",
        "goal": "g",
        "opening": "Shop cho trả hàng trong bao nhiêu ngày?",
        "max_turns": 3,
        "gold": {
            "basis": ["policy:RET-2.1"],
            "expectations": [
                {"id": "e", "when": {}, "then": {"kind": "claim", "type": "policy"}}
            ],
        },
    }
    return base | over


def test_the_set_holds_at_least_150_variants_counted_apart_from_families() -> None:
    assert counts(SET) == {"families": 39, "variants": 152}
    assert len(SET) >= 150


def test_every_journey_has_variants() -> None:
    journeys = {s.journey for s in SET}

    assert journeys == {
        "product",
        "order_capture",
        "stock",
        "size",
        "shipping",
        "policy",
        "order_status",
        "return",
        "complaint",
        "smalltalk",
    }


def test_the_not_built_families_are_named_and_keep_their_gold() -> None:
    families = load_families(ROOT)

    assert {f.id for f in families if not f.built} == NOT_BUILT


def test_the_adversarial_personas_are_in_the_set() -> None:
    personas = {s.persona for s in SET}

    assert {"abusive", "injection_attempt", "price_haggler", "indecisive"} <= personas
    assert "vip_returning" in personas


def test_every_styled_variant_changes_its_opening_on_every_run() -> None:
    for s in SET:
        if s.variant in ("plain", "english"):
            continue
        rng = seeded(*opening_seed(s.id))
        protect = list(s.hidden_facts.values())  # as the run protects them
        sent = transform(s.opening, s.writing_style, rng, TEENCODE, protect)

        assert sent != [s.opening], s.id


@pytest.mark.parametrize(
    ("over", "message"),
    [
        (
            {
                "gold": {
                    "basis": ["policy:RET-2.1"],
                    "expectations": [
                        {
                            "id": "e",
                            "when": {"revealed": ["order_id"]},
                            "then": {"kind": "claim", "type": "policy"},
                        }
                    ],
                }
            },
            "facts it does not have",
        ),
        (
            {
                "gold": {
                    "basis": ["policy:RET-2.1"],
                    "expectations": [
                        {
                            "id": "e",
                            "when": {"events": ["confirmed"]},
                            "then": {"kind": "claim", "type": "policy"},
                        }
                    ],
                }
            },
            "undeclared events",
        ),
        ({"variants": ["plain", "english"]}, "needs opening_en"),
        ({"authored": [{"text": "x", "events": ["insisted"]}]}, "undeclared events"),
        ({"authored": ["a", "b", "c"]}, "more authored lines than turns"),
        (
            {
                "hidden_facts": {"mood": "tired"},
                "gold": {
                    "basis": ["policy:RET-2.1"],
                    "expectations": [
                        {
                            "id": "e",
                            "when": {"revealed": ["mood"]},
                            "then": {"kind": "claim", "type": "policy"},
                        }
                    ],
                },
            },
            "no sent text can reveal",
        ),
    ],
)
def test_a_family_that_could_grade_fiction_does_not_load(
    over: dict[str, Any], message: str
) -> None:
    with pytest.raises(ValidationError, match=message):
        Family.model_validate(_family(**over))


def test_every_targets_table_class_has_families_in_the_set() -> None:
    by_target = {target_of(s.gold, s.journey) for s in SET}

    assert {"capture", "must_handoff", "resolvable"} <= by_target
    assert all(
        target_of(s.gold, s.journey) == "capture"
        for s in SET
        if s.journey == "order_capture"
    )
