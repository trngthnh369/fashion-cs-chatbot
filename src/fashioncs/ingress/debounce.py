"""Debounce: when a queued message may start its turn (Phase 6 slice 2).

Customers often send a question in pieces ("shop ơi", "áo này còn size M
không", "màu đen nha"). Each message is stored at once, but it becomes
claimable only after ``wait`` with no newer message of the same chat; a burst
that is so far only a greeting waits ``greeting_wait``; no message waits past
``cap`` from the first message of its burst. The worker then takes the whole
burst and one turn answers it.

The hold is the row's ``not_before``, computed when the row is stored: the
queue's single gate, so a retry's backoff is never shortened by the cap.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from datetime import datetime, timedelta

from fashioncs.config import Settings

# Messages that only call for attention: the turn waits for the question.
GREETINGS = frozenset(
    {
        "shop oi",
        "shop",
        "sop oi",
        "ad oi",
        "ad",
        "admin oi",
        "alo",
        "a lo",
        "hello",
        "hi",
        "hey",
        "chao",
        "chao shop",
        "chao ad",
        "xin chao",
        "xin chao shop",
        "em oi",
        "e oi",
        "oi",
        "co ai khong",
        "shop co do khong",
    }
)
# Particles that do not change a greeting ("shop ơi ạ", "chào shop nha").
PARTICLES = frozenset({"a", "ah", "nhe", "nha", "voi"})
# Longer than any greeting: never normalised, never scanned (a flood of long
# texts costs nothing here).
GREETING_MAX_CHARS = 48
_NOT_WORD = re.compile(r"[^\w\s]+")


@dataclass(frozen=True, slots=True)
class Debounce:
    wait: timedelta
    greeting_wait: timedelta
    cap: timedelta

    @classmethod
    def from_settings(cls, settings: Settings) -> Debounce:
        return cls(
            wait=timedelta(milliseconds=settings.ingress_debounce_ms),
            greeting_wait=timedelta(milliseconds=settings.ingress_debounce_greeting_ms),
            cap=timedelta(milliseconds=settings.ingress_debounce_max_ms),
        )

    def hold(self, now: datetime, first: datetime | None, greeting: bool) -> datetime:
        """When a message stored ``now`` may start its turn.

        ``first``: when the burst it joins began (None: it starts one).
        ``greeting``: the burst so far is only greetings.
        """
        wait = self.greeting_wait if greeting else self.wait
        start = first if first is not None and first <= now else now
        return min(now + wait, start + self.cap)


def _plain_words(text: str) -> list[str]:
    """Lowercase words, without accents, punctuation or emoji."""
    decomposed = unicodedata.normalize("NFD", text.lower().replace("đ", "d"))
    bare = "".join(c for c in decomposed if unicodedata.category(c) != "Mn")
    return _NOT_WORD.sub(" ", bare).split()


def _repeats(words: list[str]) -> bool:
    """One greeting said once or several times: "alo", "alo alo", "hi hi hi"."""
    for size in range(1, len(words) + 1):
        times, rest = divmod(len(words), size)
        unit = words[:size]
        if rest == 0 and unit * times == words and " ".join(unit) in GREETINGS:
            return True
    return False


def is_greeting(text: str | None) -> bool:
    """A message that only calls for attention ("shop ơi", "alo alo", "hi ạ")."""
    if not text or len(text) > GREETING_MAX_CHARS:
        return False  # an image, an empty message or a real text is not one
    words = _plain_words(text)
    while words and words[-1] in PARTICLES:
        words.pop()
    return bool(words) and _repeats(words)
