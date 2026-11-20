"""Shared, expensive fixtures for the data tests (generated once per session)."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from fashioncs.data.dataset import Dataset
from fashioncs.data.generate import generate
from fashioncs.knowledge.sources import KnowledgeBase, load_knowledge

REPO_ROOT = Path(__file__).resolve().parents[2]
KNOWLEDGE_DIR = REPO_ROOT / "knowledge"


@pytest.fixture(scope="session")
def knowledge() -> KnowledgeBase:
    return load_knowledge(KNOWLEDGE_DIR)


@pytest.fixture(scope="session")
def dataset(knowledge: KnowledgeBase) -> Iterator[Dataset]:
    """Shared and read-only: a test that mutates it must copy the tables first.

    ``Dataset`` is frozen but its rows are plain dicts, so the guarantee is checked
    at teardown: a test that mutated the shared rows fails the session loudly
    instead of poisoning whichever test happens to run next.
    """
    shared = generate(knowledge)
    digest = shared.sha256()
    yield shared
    assert shared.sha256() == digest, "a test mutated the shared dataset"
