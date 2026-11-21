"""Embedding model candidates and their download (Phase 3, section 3.5).

Candidates are the int8 ONNX exports of each model, pinned to a repository commit.
The dev machine has about 4.5 GB free on the cache drive, so the bake-off is limited
to int8 weights (all four fit in about 1.1 GB) and the download refuses to go past
``CACHE_BUDGET_BYTES``. Reduced bake-off: no fp32 weights and no Vietnamese-only
model (the maintained ones need a word segmenter first) [speculation:prior].
"""

from __future__ import annotations

import shutil
from dataclasses import replace
from pathlib import Path
from typing import Protocol

from fashioncs.retrieval.encoder import EncoderSpec

CACHE_BUDGET_BYTES = 1_500_000_000
MIN_FREE_AFTER_BYTES = 2_500_000_000  # the drive also holds Docker and the uv cache
TOKENIZER_FILE = "tokenizer.json"

E5_SMALL = EncoderSpec(
    name="multilingual-e5-small-int8",
    model_id="Xenova/multilingual-e5-small",
    revision="761b726dd34fb83930e26aab4e9ac3899aa1fa78",
    onnx_file="onnx/model_quantized.onnx",
    dim=384,
    query_prefix="query: ",
    doc_prefix="passage: ",
    pooling="mean",
    dtype="int8",
)
E5_BASE = EncoderSpec(
    name="multilingual-e5-base-int8",
    model_id="Xenova/multilingual-e5-base",
    revision="1ec9243030a27d1a115d5c340572074c125b58b2",
    onnx_file="onnx/model_quantized.onnx",
    dim=768,
    query_prefix="query: ",
    doc_prefix="passage: ",
    pooling="mean",
    dtype="int8",
)
MINILM = EncoderSpec(
    name="paraphrase-multilingual-minilm-l12-int8",
    model_id="Xenova/paraphrase-multilingual-MiniLM-L12-v2",
    revision="2c4055b12046f11709e9df2c122e59ffbdc2f900",
    onnx_file="onnx/model_quantized.onnx",
    dim=384,
    query_prefix="",
    doc_prefix="",
    pooling="mean",
    dtype="int8",
)
BGE_M3 = EncoderSpec(
    name="bge-m3-int8",
    model_id="Xenova/bge-m3",
    revision="4de13258303883538bd53b696b452bf8099f0858",
    onnx_file="onnx/model_quantized.onnx",
    dim=1024,
    query_prefix="",
    doc_prefix="",
    pooling="cls",
    dtype="int8",
    max_length=1024,
)
# Generation 2: the same weights, every text embedded alone (deterministic).
BGE_M3_ALONE = replace(BGE_M3, name="bge-m3-int8-alone", max_batch=1)
CANDIDATES: dict[str, EncoderSpec] = {
    s.name: s for s in (E5_SMALL, MINILM, E5_BASE, BGE_M3)
}


class DiskBudgetError(RuntimeError):
    pass


class ModelFiles(Protocol):
    """What the download needs: an embedding or a reranker spec."""

    @property
    def name(self) -> str: ...
    @property
    def model_id(self) -> str: ...
    @property
    def revision(self) -> str: ...
    @property
    def onnx_file(self) -> str: ...


def model_dir(spec: ModelFiles) -> Path:
    """Reuse the pinned tokenizer and ONNX file, downloading only what is missing.

    A fully cached model needs no network. A download is checked against the
    disk budget first; a file whose size the hub does not report is refused.
    """
    files = (TOKENIZER_FILE, spec.onnx_file)
    cached = {f: _cached(spec, f) for f in files}
    missing = [f for f, path in cached.items() if path is None]
    if missing:
        _download(spec, missing)
        cached = {f: _cached(spec, f) for f in files}
    tokenizer = cached[TOKENIZER_FILE]
    if tokenizer is None or cached[spec.onnx_file] is None:
        raise FileNotFoundError(f"{spec.name}: model files missing after download")
    # hf_hub_download keeps the repository layout under the snapshot folder.
    return tokenizer.parent


def _download(spec: ModelFiles, filenames: list[str]) -> None:
    from huggingface_hub import HfApi, hf_hub_download

    info = HfApi().model_info(
        spec.model_id, revision=spec.revision, files_metadata=True
    )
    sizes = {s.rfilename: s.size for s in info.siblings or []}
    unknown = [f for f in filenames if not sizes.get(f)]
    if unknown:
        raise DiskBudgetError(f"{spec.name}: no size reported for {unknown}")
    needed = sum(sizes[f] or 0 for f in filenames)
    if needed > CACHE_BUDGET_BYTES:
        raise DiskBudgetError(f"{spec.name}: {needed} bytes exceeds the cache budget")
    _check_free_space(needed)
    for filename in filenames:
        hf_hub_download(spec.model_id, filename, revision=spec.revision)


def _cached(spec: ModelFiles, filename: str) -> Path | None:
    from huggingface_hub import try_to_load_from_cache

    found = try_to_load_from_cache(spec.model_id, filename, revision=spec.revision)
    return Path(found) if isinstance(found, str) else None


def free_bytes() -> int:
    """Free space on the model cache drive."""
    from huggingface_hub.constants import HF_HUB_CACHE

    root = Path(HF_HUB_CACHE)
    root.mkdir(parents=True, exist_ok=True)
    return shutil.disk_usage(root).free


def _check_free_space(needed: int) -> None:
    free = free_bytes()
    if free - needed < MIN_FREE_AFTER_BYTES:
        raise DiskBudgetError(
            f"downloading {needed} bytes would leave {free - needed} free on the "
            f"model cache drive (minimum {MIN_FREE_AFTER_BYTES})"
        )
