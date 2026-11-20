from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from fashioncs.knowledge.sources import (
    KnowledgeBase,
    SourceError,
    parse_policy_revision,
    slots,
)

VALID = """---
doc_id: demo
title: Demo
revision: 1
effective_from: 2025-01-01
effective_to: null
params:
  window_days: 7
clauses:
  DEM-1.1:
    render_vi: "Trong {{param:window_days}} ngày."
    render_en: "Within {{param:window_days}} days."
---
# Demo

## DEM-1.1 Thời hạn
Khách hàng có {{param:window_days}} ngày.
"""


def _write(tmp_path: Path, text: str, name: str = "r1.md", doc: str = "demo") -> Path:
    folder = tmp_path / "policy" / doc
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.write_text(text, encoding="utf-8")
    return path


def test_parses_a_valid_revision(tmp_path: Path) -> None:
    revision = parse_policy_revision(_write(tmp_path, VALID), tmp_path)

    assert revision.doc_id == "demo"
    assert revision.params == {"window_days": 7}
    assert revision.clauses[0].clause_id == "DEM-1.1"
    assert revision.clauses[0].title == "Thời hạn"
    assert revision.path == "policy/demo/r1.md"


@pytest.mark.parametrize(
    ("text", "name", "doc", "message"),
    [
        (VALID.replace("---\ndoc_id", "doc_id", 1), "r1.md", "demo", "front matter"),
        (
            VALID.replace("## DEM-1.1", "## DEM-1.2"),
            "r1.md",
            "demo",
            "clause ids differ",
        ),
        (VALID, "r2.md", "demo", "file name"),
        (VALID, "r1.md", "other", "directory"),
        (VALID, "rev1.md", "demo", "r<N>.md"),
        (VALID.replace("    render_en", "    render_xx"), "r1.md", "demo", "render"),
        (
            VALID.replace("Khách hàng có {{param:window_days}} ngày.\n", ""),
            "r1.md",
            "demo",
            "no text",
        ),
    ],
)
def test_malformed_revisions_are_rejected(
    tmp_path: Path, text: str, name: str, doc: str, message: str
) -> None:
    with pytest.raises(SourceError, match=message):
        parse_policy_revision(_write(tmp_path, text, name, doc), tmp_path)


def test_slots_are_extracted() -> None:
    assert slots("a {{param:x}} b {{ param:y_2 }}") == [
        ("param", "x"),
        ("param", "y_2"),
    ]


def test_returns_revision_is_selected_by_vietnam_local_date(
    knowledge: KnowledgeBase,
) -> None:
    assert knowledge.revision_at("returns", date(2026, 9, 30)).revision == 1
    assert knowledge.revision_at("returns", date(2026, 10, 1)).revision == 2
    assert knowledge.revision_at("returns", date(2026, 11, 20)).revision == 2


def test_returns_window_changes_between_revisions(knowledge: KnowledgeBase) -> None:
    r1, r2 = knowledge.revisions("returns")

    assert r1.params["return_window_days"] != r2.params["return_window_days"]
    assert "RET-2.4" not in {c.clause_id for c in r1.clauses}
    assert "RET-2.4" in {c.clause_id for c in r2.clauses}


def test_every_policy_document_and_guide_is_loaded(knowledge: KnowledgeBase) -> None:
    assert {r.doc_id for r in knowledge.policies} == {
        "returns",
        "exchange",
        "warranty",
        "shipping",
        "payment",
        "privacy",
        "loyalty",
    }
    assert knowledge.faq.entries
    assert knowledge.size_guide.entries
    assert knowledge.care_guide.entries


def test_no_revision_covers_a_date_twice(knowledge: KnowledgeBase) -> None:
    with pytest.raises(LookupError):
        knowledge.revision_at("returns", date(2024, 12, 31))


@pytest.mark.parametrize(
    ("text", "message"),
    [
        (VALID.replace('render_vi: "Trong', 'render_vi: ""  # "Trong'), "render_vi"),
        (VALID.replace("params:\n", "params: [\n"), "not valid YAML"),
    ],
)
def test_empty_renderings_and_bad_yaml_are_source_errors(
    tmp_path: Path, text: str, message: str
) -> None:
    with pytest.raises(SourceError, match=message):
        parse_policy_revision(_write(tmp_path, text), tmp_path)


def test_missing_file_is_a_source_error(tmp_path: Path) -> None:
    with pytest.raises(SourceError, match="cannot read"):
        parse_policy_revision(tmp_path / "policy" / "demo" / "r1.md", tmp_path)


def test_line_endings_do_not_change_the_parsed_text(tmp_path: Path) -> None:
    lf = parse_policy_revision(_write(tmp_path, VALID), tmp_path)
    crlf_path = _write(tmp_path, "", doc="demo")
    crlf_path.write_bytes(VALID.replace("\n", "\r\n").encode("utf-8"))

    crlf = parse_policy_revision(crlf_path, tmp_path)

    assert crlf.clauses == lf.clauses
