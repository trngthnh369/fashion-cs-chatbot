"""Sentence encoders behind one port (Phase 3, section 3.5).

- ``OnnxEncoder``: a local multilingual model run with onnxruntime on the CPU
  (no second provider key, no torch); weights come from the Hugging Face cache at a
  pinned revision.
- ``CachedEncoder``: the committed embedding cache. CI and the keyless tests use it;
  a missing or mismatched entry fails with a message naming
  ``fashioncs embed-cache refresh``, never a silent fallback.

``EncoderSpec.fingerprint`` is the embedding generation's identity: the same
fingerprint must hold for the index, the cache and the query path.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

import numpy as np
import numpy.typing as npt

from fashioncs.knowledge.normalize import NORMALIZER_VERSION

Kind = Literal["query", "doc"]
Vectors = npt.NDArray[np.float32]
CACHE_MANIFEST = "manifest.json"
CACHE_VECTORS = "vectors.npy"
# Stored half precision to keep the committed cache small; served as float32.
CACHE_DTYPE = np.float16
REFRESH_HINT = "run `uv run fashioncs embed-cache refresh` with the model installed"
# Queries are cached the way serving embeds them: one per encoder call. The int8
# graph quantizes activations per batch, so a query embedded inside a batch of 16
# differs from the served vector (cosine about 0.985 on dev; phase-03-rag.md,
# "Serving skew"). Doc rows keep their batched vectors until a new generation.
QUERY_BATCH = 1


@dataclass(frozen=True, slots=True)
class EncoderSpec:
    name: str
    model_id: str
    revision: str  # the model repository commit the weights come from
    onnx_file: str
    dim: int
    query_prefix: str
    doc_prefix: str
    pooling: Literal["mean", "cls"]
    dtype: str
    max_length: int = 512
    normalize: bool = True
    # Texts per encoder call; None lets the caller batch. The int8 graph quantizes
    # activations per batch, so only a size of 1 gives every text the same vector
    # wherever it is embedded (generation 2; phase-03-rag.md, "Generation 2").
    max_batch: int | None = None

    def __post_init__(self) -> None:
        batch = self.max_batch
        if batch is not None and (type(batch) is not int or batch < 1):
            raise ValueError(f"{self.name}: max_batch must be None or >= 1")

    def fingerprint(self) -> dict[str, Any]:
        fields = asdict(self)
        if fields["max_batch"] is None:
            # Unset in the specs that predate the field, so their fingerprints
            # (generation 1, pinned by migration 0005) stay as they were.
            del fields["max_batch"]
        fields["normalizer_version"] = NORMALIZER_VERSION
        return fields

    def fingerprint_hash(self) -> str:
        raw = json.dumps(self.fingerprint(), sort_keys=True)
        return hashlib.sha256(raw.encode()).hexdigest()[:16]

    def model_input(self, text: str, kind: Kind) -> str:
        prefix = self.query_prefix if kind == "query" else self.doc_prefix
        return f"{prefix}{text}"


class Encoder(Protocol):
    spec: EncoderSpec

    def encode(self, texts: Sequence[str], kind: Kind) -> Vectors: ...


class EmbeddingCacheMiss(LookupError):
    pass


def cache_key(spec: EncoderSpec, text: str, kind: Kind) -> str:
    raw = f"{spec.fingerprint_hash()}\x00{kind}\x00{spec.model_input(text, kind)}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def vector_checksum(vector: npt.NDArray[np.floating[Any]]) -> str:
    return hashlib.sha256(np.ascontiguousarray(vector).tobytes()).hexdigest()[:16]


class OnnxEncoder:
    """Transformer encoder in onnxruntime: tokenizer.json + one ONNX graph."""

    def __init__(self, spec: EncoderSpec, model_dir: Path, threads: int = 2) -> None:
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.spec = spec
        self._tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self._tokenizer.enable_truncation(max_length=spec.max_length)
        self._tokenizer.enable_padding()
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        self._session = ort.InferenceSession(
            str(model_dir / spec.onnx_file),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        self._inputs = {i.name for i in self._session.get_inputs()}

    def encode(self, texts: Sequence[str], kind: Kind, batch: int = 16) -> Vectors:
        if self.spec.max_batch is not None:
            batch = min(batch, self.spec.max_batch)
        if batch < 1:
            raise ValueError(f"batch must be >= 1, got {batch}")
        out: list[Vectors] = []
        for start in range(0, len(texts), batch):
            chunk = [
                self.spec.model_input(t, kind) for t in texts[start : start + batch]
            ]
            out.append(self._encode_batch(chunk))
        if not out:
            return np.zeros((0, self.spec.dim), dtype=np.float32)
        return np.concatenate(out)

    def _encode_batch(self, texts: list[str]) -> Vectors:
        encodings = self._tokenizer.encode_batch(texts)
        ids = np.array([e.ids for e in encodings], dtype=np.int64)
        mask = np.array([e.attention_mask for e in encodings], dtype=np.int64)
        feeds = {"input_ids": ids, "attention_mask": mask}
        if "token_type_ids" in self._inputs:
            feeds["token_type_ids"] = np.zeros_like(ids)
        hidden = self._session.run(None, feeds)[0].astype(np.float32)
        if self.spec.pooling == "cls":
            pooled = hidden[:, 0, :]
        else:
            weights = mask[:, :, None].astype(np.float32)
            pooled = (hidden * weights).sum(axis=1) / np.clip(
                weights.sum(axis=1), 1e-9, None
            )
        if pooled.shape[1] != self.spec.dim:
            raise ValueError(f"{self.spec.name}: dim {pooled.shape[1]} != spec")
        if self.spec.normalize:
            pooled = pooled / np.clip(
                np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12, None
            )
        result: Vectors = pooled.astype(np.float32)
        return result


class CachedEncoder:
    """Vectors from the committed cache, checked against the generation."""

    def __init__(self, spec: EncoderSpec, cache_dir: Path) -> None:
        self.spec = spec
        manifest_path = cache_dir / CACHE_MANIFEST
        if not manifest_path.exists():
            raise EmbeddingCacheMiss(f"{cache_dir}: no embedding cache; {REFRESH_HINT}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("fingerprint") != spec.fingerprint():
            raise EmbeddingCacheMiss(
                f"{cache_dir}: cache fingerprint differs from {spec.name}; "
                f"{REFRESH_HINT}"
            )
        vectors = np.load(cache_dir / CACHE_VECTORS)
        if vectors.dtype != CACHE_DTYPE or vectors.shape[1:] != (spec.dim,):
            raise EmbeddingCacheMiss(f"{cache_dir}: bad vector array; {REFRESH_HINT}")
        self._vectors = vectors
        # None for a cache written before query rows were embedded one by one.
        batch = manifest.get("query_batch")
        if batch is not None and type(batch) is not int:  # a bool is not a size
            raise EmbeddingCacheMiss(
                f"{cache_dir}: bad query_batch {batch!r} in the manifest; "
                f"{REFRESH_HINT}"
            )
        self.query_batch: int | None = batch
        self._index: dict[str, tuple[int, str]] = {
            key: (int(row), checksum)
            for key, (row, checksum) in manifest["entries"].items()
        }

    def __len__(self) -> int:
        return len(self._index)

    def encode(self, texts: Sequence[str], kind: Kind) -> Vectors:
        if kind == "query" and texts and self.query_batch != QUERY_BATCH:
            raise EmbeddingCacheMiss(
                f"cached query vectors were embedded in batches, not as served "
                f"(query_batch {self.query_batch!r}); {REFRESH_HINT}"
            )
        rows: list[Vectors] = []
        for text in texts:
            found = self._index.get(cache_key(self.spec, text, kind))
            if found is None:
                # A digest, not the text: queries are customer messages.
                digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
                raise EmbeddingCacheMiss(
                    f"no cached {kind} vector for text sha256:{digest}; {REFRESH_HINT}"
                )
            row, checksum = found
            vector = self._vectors[row]
            if vector_checksum(vector) != checksum:
                raise EmbeddingCacheMiss(f"cache row {row} is corrupt; {REFRESH_HINT}")
            rows.append(vector.astype(np.float32))
        if not rows:
            return np.zeros((0, self.spec.dim), dtype=np.float32)
        return np.stack(rows)


def _reusable(spec: EncoderSpec, cache_dir: Path) -> CachedEncoder | None:
    try:
        return CachedEncoder(spec, cache_dir)
    except EmbeddingCacheMiss:
        return None


def write_cache(
    spec: EncoderSpec,
    cache_dir: Path,
    items: Sequence[tuple[str, Kind]],
    encoder: Encoder,
) -> int:
    """Write the cache for ``items`` (deduplicated, docs then queries, sorted).

    Rows already cached under the same fingerprint are reused, so adding inputs
    only embeds the new ones; inputs no longer listed are dropped. Queries are
    embedded one per call (``QUERY_BATCH``), as serving embeds them; query rows
    of a cache written in batches are embedded again.
    """
    unique = sorted(set(items))
    ordered = [i for i in unique if i[1] == "doc"] + [
        i for i in unique if i[1] == "query"
    ]
    previous = _reusable(spec, cache_dir)
    matrix = np.zeros((len(ordered), spec.dim), dtype=CACHE_DTYPE)
    missing: dict[Kind, list[int]] = {"doc": [], "query": []}
    for row, (text, kind) in enumerate(ordered):
        try:
            if previous is None:
                raise EmbeddingCacheMiss(text)
            matrix[row] = previous.encode([text], kind)[0]
        except EmbeddingCacheMiss:
            missing[kind].append(row)
    if missing["doc"]:
        vectors = encoder.encode([ordered[r][0] for r in missing["doc"]], "doc")
        matrix[missing["doc"]] = vectors.astype(CACHE_DTYPE)
    for row in missing["query"]:
        matrix[row] = encoder.encode([ordered[row][0]], "query")[0].astype(CACHE_DTYPE)
    entries = {
        cache_key(spec, text, kind): (row, vector_checksum(matrix[row]))
        for row, (text, kind) in enumerate(ordered)
    }
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.save(cache_dir / CACHE_VECTORS, matrix)
    manifest = {
        "fingerprint": spec.fingerprint(),
        "rows": len(ordered),
        "dtype": "float16",
        "dim": spec.dim,
        "query_batch": QUERY_BATCH,
        "entries": entries,
        # The exact model input of every row, for audit and parity probes.
        "inputs": [[kind, spec.model_input(text, kind)] for text, kind in ordered],
    }
    (cache_dir / CACHE_MANIFEST).write_text(
        json.dumps(manifest, sort_keys=True, indent=0), encoding="utf-8"
    )
    return len(ordered)
