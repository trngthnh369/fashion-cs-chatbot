"""The golden retrieval set (Phase 3, section 3.6): load, validate, filter, vary, split.

Base queries are authored in ``eval/golden/source/*.yaml`` (brief:
``eval/golden/AUTHORING.md``). Everything else is derived here, deterministically:

- validation against the knowledge and the catalog (ids exist, revision in force);
- the leakage filter: a base query whose distinct content tokens overlap its target
  text by more than ``MAX_OVERLAP`` is dropped (with its variants);
- variants: no accent, teencode and one typo, plus the authored English;
- the split: groups (``family`` + ``group``) go whole to dev or test, balanced per
  kind, so paraphrases and variants never straddle the two.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import date
from enum import StrEnum
from pathlib import Path
from typing import Any

import yaml

from fashioncs.knowledge.normalize import STOPWORDS, tokens, unaccent
from fashioncs.knowledge.snapshot import snapshot_at
from fashioncs.knowledge.sources import KnowledgeBase

MAX_OVERLAP = 0.5
SPLITS = ("dev", "test")
_TEENCODE_OUT = (
    ("không", "ko"),
    ("được", "dc"),
    ("sản phẩm", "sp"),
    ("bao nhiêu", "bn"),
    ("như thế nào", "ntn"),
    ("chuyển khoản", "ck"),
    ("giao hàng", "ship"),
    ("mình", "mik"),
    ("với", "vs"),
    ("vậy", "z"),
    ("rồi", "r"),
    ("gì", "j"),
)


class Kind(StrEnum):
    ANSWERABLE = "answerable"
    HARD_NEGATIVE = "hard_negative"
    OFF_TOPIC = "off_topic"
    PRODUCT = "product"


class Action(StrEnum):
    ANSWER = "answer"
    ASK_CONDITION = "ask_condition"
    CORRECT_PREMISE = "correct_premise"
    ABSTAIN = "abstain"


SUBTYPES: dict[Kind, frozenset[str | None]] = {
    Kind.ANSWERABLE: frozenset({None}),
    Kind.PRODUCT: frozenset({None}),
    Kind.HARD_NEGATIVE: frozenset(
        {
            "false_premise",
            "missing_condition",
            "exception_dependent",
            "superseded_revision",
            "not_covered",
        }
    ),
    Kind.OFF_TOPIC: frozenset({"chit_chat", "other_domain", "out_of_scope_service"}),
}
NO_EVIDENCE_SUBTYPES = frozenset({"not_covered"})
VARIANTS = ("accented", "no_accent", "teencode", "typo", "english")
# Sources that say the same thing; a hit on either counts for both.
EQUIVALENT_SOURCES: tuple[frozenset[str], ...] = (
    frozenset({"FAQ-002", "SHP-1.4"}),
    frozenset({"FAQ-003", "PAY-1.1"}),
)


def canonical(source_id: str) -> str:
    """One id per equivalence class (the smallest), for scoring."""
    for group in EQUIVALENT_SOURCES:
        if source_id in group:
            return min(group)
    return source_id


def canonical_ids(ids: Iterable[str]) -> list[str]:
    """Canonical ids in first-seen order, duplicates removed."""
    return list(dict.fromkeys(canonical(i) for i in ids))


@dataclass(frozen=True, slots=True)
class GoldenItem:
    query_id: str
    group_id: str
    family: str
    kind: Kind
    subtype: str | None
    query: str
    english: str
    as_of: date
    action: Action
    evidence: tuple[str, ...]
    filters: Mapping[str, Any] | None
    revisions: Mapping[str, int]  # policy evidence clause -> revision in force
    split: str = ""
    # Other minimal evidence sets that alone support the same correct action
    # (e.g. the FAQ staff path for a defect); scoring takes the best set.
    alternatives: tuple[tuple[str, ...], ...] = ()
    variants: Mapping[str, str] = field(default_factory=dict)
    overlap: float = 0.0

    @property
    def answerable(self) -> bool:
        """Has evidence that retrieval must find."""
        return bool(self.evidence)


def teencode_variant(text: str) -> str:
    out = text
    for phrase, short in _TEENCODE_OUT:
        out = re.sub(rf"(?<!\w){re.escape(phrase)}(?!\w)", short, out, flags=re.I)
    return out


def typo_variant(text: str, seed: str) -> str:
    """Swap two adjacent letters inside one word longer than three letters."""
    words = text.split(" ")
    candidates = [i for i, w in enumerate(words) if sum(c.isalpha() for c in w) > 3]
    if not candidates:
        return text
    pick = int(hashlib.sha256(seed.encode()).hexdigest(), 16)
    index = candidates[pick % len(candidates)]
    word = words[index]
    letters = [
        i for i in range(len(word) - 1) if word[i].isalpha() and word[i + 1].isalpha()
    ]
    at = letters[(pick // 7) % len(letters)]
    words[index] = word[:at] + word[at + 1] + word[at] + word[at + 2 :]
    return " ".join(words)


def content_tokens(text: str) -> set[str]:
    return {t for t in tokens(text) if t not in STOPWORDS and not t.isdigit()}


def overlap(query: str, target: str) -> float:
    """Share of the query's distinct content tokens found in the target text."""
    wanted = content_tokens(query)
    if not wanted:
        return 0.0
    return len(wanted & content_tokens(target)) / len(wanted)


class GoldenError(ValueError):
    pass


def load_sources(source_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(source_dir.glob("*.yaml")):
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            raise GoldenError(f"{path}: expected a list of items")
        for row in data:
            if not isinstance(row, dict):
                raise GoldenError(f"{path}: every item is a mapping")
            rows.append({**row, "_file": path.name})
    return rows


@dataclass(frozen=True, slots=True)
class Corpus:
    """Target texts by id, for validation and the overlap filter."""

    knowledge: KnowledgeBase
    entries: Mapping[str, str]  # FAQ / guide id -> title + answer
    styles: Mapping[str, tuple[bool, str]]  # style code -> (active, doc text)

    def policy_text(self, clause_id: str, day: date) -> tuple[int, str] | None:
        found = snapshot_at(self.knowledge, day).clause(clause_id)
        if found is None:
            return None
        revision, clause = found
        return revision.revision, f"{clause.title} {clause.text}"


def build_corpus(
    knowledge: KnowledgeBase, styles: Mapping[str, tuple[bool, str]]
) -> Corpus:
    entries = {
        e.entry_id: f"{e.title} {e.answer}"
        for d in knowledge.entry_documents()
        for e in d.entries
    }
    return Corpus(knowledge=knowledge, entries=entries, styles=styles)


def _parse(row: dict[str, Any], corpus: Corpus) -> tuple[GoldenItem, list[str]]:
    where = f"{row.get('_file')}:{row.get('id')}"
    try:
        kind = Kind(row["kind"])
        action = Action(row["action"])
        as_of = (
            row["as_of"]
            if isinstance(row["as_of"], date)
            else date.fromisoformat(str(row["as_of"]))
        )
        evidence = tuple(str(e) for e in row.get("evidence") or ())
        alternatives = tuple(
            tuple(str(e) for e in group) for group in row.get("alternatives") or ()
        )
        subtype = row.get("subtype")
        query, english = str(row["query"]).strip(), str(row["english"]).strip()
        query_id, group, family = str(row["id"]), str(row["group"]), str(row["family"])
    except (KeyError, ValueError, TypeError) as exc:
        raise GoldenError(f"{where}: {exc}") from exc
    if subtype not in SUBTYPES[kind]:
        raise GoldenError(f"{where}: subtype {subtype!r} not allowed for {kind}")
    if not query or not english:
        raise GoldenError(f"{where}: empty query or english")
    needs_evidence = kind in (Kind.ANSWERABLE, Kind.PRODUCT) or (
        kind is Kind.HARD_NEGATIVE and subtype not in NO_EVIDENCE_SUBTYPES
    )
    if needs_evidence != bool(evidence):
        raise GoldenError(
            f"{where}: evidence {'missing' if needs_evidence else 'not allowed'}"
        )
    if kind is Kind.OFF_TOPIC and action is not Action.ABSTAIN:
        raise GoldenError(f"{where}: off-topic items abstain")
    if alternatives and (not evidence or kind is Kind.PRODUCT):
        raise GoldenError(f"{where}: alternatives need policy or entry evidence")
    if any(not group or set(group) == set(evidence) for group in alternatives):
        raise GoldenError(f"{where}: an alternative must be a different, non-empty set")
    revisions: dict[str, int] = {}
    targets: list[str] = []
    # Alternatives are accepted answers too, so the leakage filter covers them.
    for target in (*evidence, *(e for group in alternatives for e in group)):
        if kind is Kind.PRODUCT:
            style = corpus.styles.get(target)
            if style is None or not style[0]:
                raise GoldenError(f"{where}: {target} is not an active style")
            targets.append(style[1])
        elif target in corpus.entries:
            targets.append(corpus.entries[target])
        else:
            found = corpus.policy_text(target, as_of)
            if found is None:
                raise GoldenError(f"{where}: {target} is not in force on {as_of}")
            revisions[target] = found[0]
            targets.append(found[1])
    item = GoldenItem(
        query_id=query_id,
        group_id=group,
        family=family,
        kind=kind,
        subtype=subtype,
        query=query,
        english=english,
        as_of=as_of,
        action=action,
        evidence=evidence,
        filters=row.get("filters") or None,
        revisions=revisions,
        alternatives=alternatives,
    )
    return item, targets


def _variants(item: GoldenItem) -> dict[str, str]:
    return {
        "accented": item.query,
        "no_accent": unaccent(item.query),
        "teencode": teencode_variant(item.query),
        "typo": typo_variant(item.query, item.query_id),
        "english": item.english,
    }


def group_key(item: GoldenItem) -> str:
    return f"{item.family}|{item.group_id}"


def _split(
    items: Sequence[GoldenItem], pinned: Mapping[str, str] | None = None
) -> dict[tuple[str, str], str]:
    """Whole groups to dev or test, alternating per kind in a hashed order.

    Groups in ``pinned`` (``eval/golden/split-assignment.json``) keep their split,
    so relabelling an item never moves items between dev and test; only groups
    the assignment has never seen are placed, balancing each kind.
    """
    pinned = pinned or {}
    groups: dict[tuple[str, str], list[GoldenItem]] = defaultdict(list)
    for item in items:
        groups[(item.family, item.group_id)].append(item)
    by_kind: dict[Kind, list[tuple[str, str]]] = defaultdict(list)
    for key, members in groups.items():
        by_kind[members[0].kind].append(key)
    assignment: dict[tuple[str, str], str] = {}
    for keys in by_kind.values():
        ordered = sorted(
            keys, key=lambda k: hashlib.sha256("|".join(k).encode()).hexdigest()
        )
        sizes = {"dev": 0, "test": 0}
        for key in ordered:
            fixed = pinned.get("|".join(key))
            if fixed is not None:
                if fixed not in SPLITS:
                    raise GoldenError(f"split assignment {key}: {fixed!r}")
                assignment[key] = fixed
                sizes[fixed] += len(groups[key])
        for key in (k for k in ordered if k not in assignment):
            target = min(SPLITS, key=lambda s: (sizes[s], s))
            assignment[key] = target
            sizes[target] += len(groups[key])
    return assignment


@dataclass(frozen=True, slots=True)
class GoldenSet:
    items: tuple[GoldenItem, ...]
    dropped: tuple[tuple[str, float], ...]  # (query_id, overlap) over MAX_OVERLAP

    def split(self, name: str) -> list[GoldenItem]:
        return [i for i in self.items if i.split == name]

    def checksum(self, name: str) -> str:
        """Every field of every item, so no edit to a frozen split goes unnoticed."""
        digest = hashlib.sha256()
        for item in sorted(self.split(name), key=lambda i: i.query_id):
            raw = json.dumps(
                asdict(item), ensure_ascii=False, sort_keys=True, default=str
            )
            digest.update(raw.encode("utf-8"))
        return digest.hexdigest()


def build_golden(
    rows: Iterable[dict[str, Any]],
    corpus: Corpus,
    pinned: Mapping[str, str] | None = None,
) -> GoldenSet:
    parsed: list[GoldenItem] = []
    dropped: list[tuple[str, float]] = []
    seen: set[str] = set()
    for row in rows:
        item, targets = _parse(row, corpus)
        if item.query_id in seen:
            raise GoldenError(f"duplicate id {item.query_id}")
        seen.add(item.query_id)
        # Per target clause or entry. Product queries are not filtered: naming the
        # category or color a style is described with is how customers shop, not a
        # paraphrase of authored text (their overlap is still recorded).
        score = max((overlap(item.query, t) for t in targets), default=0.0)
        if score > MAX_OVERLAP and item.kind is not Kind.PRODUCT:
            dropped.append((item.query_id, round(score, 3)))
            continue
        parsed.append(
            GoldenItem(
                **{
                    **{f: getattr(item, f) for f in GoldenItem.__dataclass_fields__},
                    "variants": _variants(item),
                    "overlap": round(score, 3),
                }
            )
        )
    assignment = _split(parsed, pinned)
    items = tuple(
        GoldenItem(
            **{
                **{f: getattr(i, f) for f in GoldenItem.__dataclass_fields__},
                "split": assignment[(i.family, i.group_id)],
            }
        )
        for i in parsed
    )
    return GoldenSet(items=items, dropped=tuple(dropped))
