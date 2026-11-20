"""Chunking of the authored knowledge and the catalog (Phase 3, section 3.2).

- Policy: one chunk per clause per revision, text = section path + clause text with
  params rendered from **its own revision**; ids ``RET-2.1@r2`` (``#2`` for a part).
- FAQ and guides: one chunk per entry (``FAQ-017``), section path + authored answer.
- Products: one doc per style (``PRD-SM001``): name, category, gender, material, fit,
  occasions, colors and description; never price or stock.

A clause longer than ``MAX_CHUNK_SYLLABLES`` splits at sentence boundaries, and each
part repeats the section path. ``content_hash`` covers every stored field and the
pipeline version, so any change to the text or the pipeline re-indexes the chunk.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from datetime import date
from enum import StrEnum
from pathlib import Path

from fashioncs.knowledge import normalize
from fashioncs.knowledge.normalize import clean, fold, lexical_terms, unaccent
from fashioncs.knowledge.sources import (
    SLOT,
    EntryDocument,
    KnowledgeBase,
    ParamValue,
    PolicyRevision,
)

CHUNKER_VERSION = "chunks-1"
# Vietnamese syllables (space-separated); about 350 model tokens.
MAX_CHUNK_SYLLABLES = 230
PATH_SEPARATOR = " > "
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+|\n+")


class DocType(StrEnum):
    POLICY = "policy"
    FAQ = "faq"
    SIZE_GUIDE = "size_guide"
    CARE_GUIDE = "care_guide"
    PRODUCT = "product"


def render_params(text: str, params: Mapping[str, ParamValue]) -> str:
    """Replace ``{{param:name}}`` with the revision's value (VND-style thousands)."""

    def value(match: re.Match[str]) -> str:
        kind, name = match.group(1), match.group(2)
        if kind != "param" or name not in params:
            raise KeyError(f"unresolved slot {match.group(0)}")
        raw = params[name]
        if isinstance(raw, int) and not isinstance(raw, bool) and raw >= 1000:
            return f"{raw:,}".replace(",", ".")
        return str(raw)

    return SLOT.sub(value, text)


@dataclass(frozen=True, slots=True)
class Chunk:
    chunk_id: str
    clause_id: str  # clause, entry or ``PRD-<style>`` id; shared by a clause's parts
    doc_id: str
    revision: int | None
    doc_type: DocType
    effective_from: date | None
    effective_to: date | None
    lang: str
    section_path: str
    title: str
    text: str
    depends_on: tuple[str, ...]
    part: int
    pipeline_version: str

    @property
    def text_folded(self) -> str:
        return fold(self.text)

    @property
    def lexical_text(self) -> str:
        """What the stored ``tsv`` is built from: syllables and bigrams."""
        return " ".join(lexical_terms(self.text_folded.split()))

    @property
    def title_folded(self) -> str:
        return fold(self.title)

    @property
    def token_count(self) -> int:
        return len(clean(self.text).split())

    @property
    def text_hash(self) -> str:
        """What an embedding depends on: the text and the pipeline, nothing else.

        A new revision closes the old one (``effective_to``), which changes the
        old chunks' rows but not their text, so their vectors are reused.
        """
        raw = f"{self.pipeline_version}\x00{self.text}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    @property
    def unaccented_text(self) -> str:
        return unaccent(self.text)

    @property
    def unaccented_hash(self) -> str:
        """Key of the vector of the unaccented text (for unaccented queries)."""
        raw = f"{self.pipeline_version}\x00unaccented\x00{self.unaccented_text}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    @property
    def content_hash(self) -> str:
        fields = asdict(self)
        fields["doc_type"] = self.doc_type.value
        for key in ("effective_from", "effective_to"):
            value = fields[key]
            fields[key] = value.isoformat() if value is not None else None
        raw = json.dumps(fields, ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def split_sentences(text: str, limit: int = MAX_CHUNK_SYLLABLES) -> list[str]:
    """Parts of at most ``limit`` syllables, cut only between sentences."""
    sentences = [s.strip() for s in _SENTENCE_END.split(text) if s.strip()]
    parts: list[str] = []
    current: list[str] = []
    size = 0
    for sentence in sentences:
        length = len(sentence.split())
        if current and size + length > limit:
            parts.append(" ".join(current))
            current, size = [], 0
        current.append(sentence)
        size += length
    if current:
        parts.append(" ".join(current))
    return parts


def _parts(
    section_path: str, body: str, base_id: str
) -> Iterable[tuple[str, int, str]]:
    pieces = split_sentences(body)
    for index, piece in enumerate(pieces, start=1):
        chunk_id = base_id if len(pieces) == 1 else f"{base_id}#{index}"
        yield chunk_id, index, f"{section_path}\n{piece}"


def policy_chunks(revision: PolicyRevision, pipeline_version: str) -> list[Chunk]:
    chunks: list[Chunk] = []
    for clause in revision.clauses:
        path = f"{revision.title}{PATH_SEPARATOR}{clause.title}"
        body = render_params(clause.text, revision.params)
        base = f"{clause.clause_id}@r{revision.revision}"
        for chunk_id, part, text in _parts(path, body, base):
            chunks.append(
                Chunk(
                    chunk_id=chunk_id,
                    clause_id=clause.clause_id,
                    doc_id=revision.doc_id,
                    revision=revision.revision,
                    doc_type=DocType.POLICY,
                    effective_from=revision.effective_from,
                    effective_to=revision.effective_to,
                    lang="vi",
                    section_path=path,
                    title=clause.title,
                    text=text,
                    depends_on=clause.depends_on,
                    part=part,
                    pipeline_version=pipeline_version,
                )
            )
    return chunks


_ENTRY_TYPES = {
    "faq": DocType.FAQ,
    "size_guide": DocType.SIZE_GUIDE,
    "care_guide": DocType.CARE_GUIDE,
}


def entry_chunks(document: EntryDocument, pipeline_version: str) -> list[Chunk]:
    doc_type = _ENTRY_TYPES[document.doc_id]
    chunks: list[Chunk] = []
    for entry in document.entries:
        path = f"{document.title}{PATH_SEPARATOR}{entry.title}"
        for chunk_id, part, text in _parts(path, entry.answer, entry.entry_id):
            chunks.append(
                Chunk(
                    chunk_id=chunk_id,
                    clause_id=entry.entry_id,
                    doc_id=document.doc_id,
                    revision=None,
                    doc_type=doc_type,
                    effective_from=None,
                    effective_to=None,
                    lang="vi",
                    section_path=path,
                    title=entry.title,
                    text=text,
                    depends_on=(),
                    part=part,
                    pipeline_version=pipeline_version,
                )
            )
    return chunks


def knowledge_chunks(knowledge: KnowledgeBase, pipeline_version: str) -> list[Chunk]:
    """Every revision of every policy (old ones too) plus FAQ and guides."""
    chunks: list[Chunk] = []
    for revision in knowledge.policies:
        chunks.extend(policy_chunks(revision, pipeline_version))
    for document in knowledge.entry_documents():
        chunks.extend(entry_chunks(document, pipeline_version))
    ids = [c.chunk_id for c in chunks]
    if len(set(ids)) != len(ids):
        raise ValueError("chunk ids are not unique")
    return chunks


@dataclass(frozen=True, slots=True)
class StyleFacts:
    """What a product doc may say about a style: no price, no stock."""

    style_code: str
    name: str
    category_name: str
    gender: str
    material: str
    fit: str
    occasions: tuple[str, ...]
    colors: tuple[str, ...]
    description: str


GENDER_VI = {"men": "nam", "women": "nữ", "unisex": "unisex"}


def product_chunk(style: StyleFacts, pipeline_version: str) -> Chunk:
    """``PRD-<style>``: the rendered text includes variant colors, so a new variant
    changes the hash and re-embeds the style even if ``styles.updated_at`` did not.
    """
    text = "\n".join(
        [
            style.name,
            f"{style.category_name}, {GENDER_VI.get(style.gender, style.gender)}",
            f"Chất liệu {style.material}, dáng {style.fit}",
            f"Dịp: {', '.join(style.occasions)}",
            f"Màu: {', '.join(style.colors)}",
            style.description,
        ]
    )
    return Chunk(
        chunk_id=f"PRD-{style.style_code}",
        clause_id=style.style_code,
        doc_id="catalog",
        revision=None,
        doc_type=DocType.PRODUCT,
        effective_from=None,
        effective_to=None,
        lang="vi",
        section_path=style.category_name,
        title=style.name,
        text=text,
        depends_on=(),
        part=1,
        pipeline_version=pipeline_version,
    )


def pipeline_version(teencode_path: Path) -> str:
    """Hash of the normalizer, teencode table, chunker and renderer code.

    Line endings are normalised so a checkout's CRLF never changes the hash.
    """
    files = [teencode_path, Path(normalize.__file__), Path(__file__)]
    digest = hashlib.sha256()
    digest.update(f"{normalize.NORMALIZER_VERSION}|{CHUNKER_VERSION}".encode())
    for path in files:
        digest.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()[:16]
