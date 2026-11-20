"""The issue record every check yields, and the check signature."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from fashioncs.data.dataset import Dataset
    from fashioncs.knowledge.sources import KnowledgeBase


@dataclass(frozen=True, slots=True)
class Issue:
    code: str
    where: str
    message: str

    def __str__(self) -> str:
        return f"[{self.code}] {self.where}: {self.message}"


Check = Callable[["Dataset", "KnowledgeBase"], Iterator[Issue]]
