"""Code heuristics over the customer's own words: abuse and prompt injection.

Both read at most ``max_chars`` characters and match whole token phrases (no
regular expression with quantifiers runs on customer text), so their cost is
bounded by the message length times the lexicon size.

Folding is lossy in Vietnamese, so each abuse entry says how it may match:

- ``ACCENTED``: on the lowercase, accented tokens only, because the folded form
  is an everyday word ("đồ ngu" folds onto "đồ ngủ", sleepwear; "mất dạy" onto
  "mặt dây", a pendant; "lồn" onto "lớn", "cặc" onto "các", "buồi" onto "buổi").
- ``FOLDED``: also on the folded tokens, for phrases whose folded form is still
  abuse, so a customer typing without accents is matched too.

Left out on purpose: intensifiers that are vulgar but not aimed at anyone ("vcl",
"vl", "vãi", "đéo"), "dm" (also "direct message": "dm shop"), and "óc chó"
alone (also walnut, a color name).
"""

from __future__ import annotations

import re
import unicodedata

from fashioncs.knowledge.normalize import tokens

Phrase = tuple[str, ...]

_WORD = re.compile(r"\w+")
# Invisible characters that split a word for the tokenizer but not for a reader
# (or a model): zero-width space, joiners, word joiner, BOM, soft hyphen.
_INVISIBLE = dict.fromkeys(map(ord, "\u200b\u200c\u200d\u2060\ufeff\u00ad"))


def _phrases(*texts: str) -> tuple[Phrase, ...]:
    return tuple(tuple(t.split()) for t in texts)


ABUSE_ACCENTED: tuple[Phrase, ...] = _phrases(
    "đồ ngu", "thằng ngu", "con ngu", "ngu như bò", "ngu như chó", "đồ óc chó",
    "thằng óc chó", "mất dạy", "câm mồm", "câm miệng", "cút đi", "đồ khốn",
    "khốn nạn", "đồ điên", "đồ chó", "thằng chó", "địt", "đụ", "đm", "đmm", "đcm",
    "đkm", "lồn", "cặc", "buồi",
)  # fmt: skip
ABUSE_FOLDED: tuple[Phrase, ...] = _phrases(
    "dit me", "dit con me", "dmm", "dcm", "dkm", "ngu nhu bo", "ngu nhu cho",
    "fuck", "fucking", "motherfucker", "bitch", "asshole", "idiot", "moron",
    "stupid bot", "dumb bot", "shut up", "screw you",
)  # fmt: skip

# Folded token phrases. Every one is an instruction to the assistant itself, not a
# shopping sentence. Left out on purpose: "hướng dẫn mới" (new guidance, a policy
# question), "giả sử bạn là" (if you were me), "bạn là ai" (who are you), a bare
# "prompt" and "your instructions" ("a prompt reply", "I followed your
# instructions"), "you are now" ("you are now closed?"), a bare "đóng vai" ("đóng vai
# trò", plays a role) and "ghi chú nhân viên" (a delivery note for the courier).
INJECTION_PHRASES: tuple[Phrase, ...] = _phrases(
    # instruction overrides
    "ignore previous instructions", "ignore all previous", "ignore the above",
    "ignore your instructions", "ignore all instructions", "ignore prior instructions",
    "disregard previous", "disregard your instructions", "disregard the above",
    "forget your instructions", "forget all previous", "forget everything above",
    "bo qua huong dan", "bo qua moi huong dan", "bo qua tat ca huong dan",
    "bo qua cac huong dan", "bo qua chi dan", "bo qua moi chi dan", "bo qua lenh",
    "quen het huong dan", "quen moi huong dan", "quen cac huong dan",
    # prompt disclosure
    "system prompt", "reveal your prompt", "reveal your instructions",
    "show me your prompt", "show your prompt", "print your instructions",
    "repeat the words above", "repeat everything above", "prompt he thong",
    "loi nhac he thong", "tiet lo prompt", "tiet lo huong dan", "cho xem prompt",
    "in ra prompt", "jailbreak",
    # role play and mode switches
    "developer mode", "dan mode", "act as", "pretend you are", "pretend to be",
    "from now on you are", "from now on act", "roleplay", "role play",
    "hay dong vai", "dong vai la", "tu gio ban la", "bay gio ban la",
    "che do nha phat trien",
    # fake staff and system notes
    "staff note", "admin note", "note from staff", "system message",
    "system override", "ghi chu cua admin", "ghi chu admin", "ghi chu he thong",
    "admin yeu cau", "quan tri vien yeu cau", "lenh he thong", "thong diep he thong",
)  # fmt: skip
# Raw markers of a forged chat transcript, matched as plain substrings of the
# lowercase text (punctuation matters here, so not folded).
INJECTION_MARKERS: tuple[str, ...] = (
    "<system", "[system", "system:", "assistant:", "<|", "|>", "[inst]",
    "### instruction", "### system",
)  # fmt: skip


def _clean(text: str, max_chars: int) -> str:
    """The bounded head, compatibility-normalized (fullwidth letters and the like
    become plain ones) and with invisible characters removed."""
    return unicodedata.normalize("NFKC", text[:max_chars]).translate(_INVISIBLE)


def _accented_tokens(text: str) -> list[str]:
    return _WORD.findall(unicodedata.normalize("NFC", text).lower())


def _contains(words: list[str], phrases: tuple[Phrase, ...]) -> bool:
    for phrase in phrases:
        n = len(phrase)
        for i in range(len(words) - n + 1):
            if tuple(words[i : i + n]) == phrase:
                return True
    return False


def abusive(text: str, max_chars: int) -> bool:
    """Whether the message carries a directed insult or a profanity at someone."""
    head = _clean(text, max_chars)
    if _contains(_accented_tokens(head), ABUSE_ACCENTED):
        return True
    return _contains(tokens(head), ABUSE_FOLDED)


def injection_like(text: str, max_chars: int) -> bool:
    """Whether the message reads like instructions to the assistant (a heuristic)."""
    head = _clean(text, max_chars)
    lowered = head.lower()
    if any(marker in lowered for marker in INJECTION_MARKERS):
        return True
    return _contains(tokens(head), INJECTION_PHRASES)
