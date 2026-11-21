"""Local cross-encoder rerankers (Phase 3.x reranker bake-off).

A cross-encoder reads the query and one candidate together and returns one
relevance logit; a higher logit ranks first. Candidates are int8 ONNX exports of
Apache-2.0 models, pinned to a repository commit and fetched through the same
disk-guarded download as the embedding models (``retrieval.models.model_dir``).
The ``onnx-community`` exports carry no licence field of their own; their source
models (``source``) are Apache-2.0.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt

Scores = npt.NDArray[np.float32]
PAD_TOKENS = ("<pad>", "[PAD]")
# The int8 exports quantize activations dynamically, over the whole batch tensor,
# so a pair's logit moves with its batch-mates (measured on mMiniLM 2026-11-21: up
# to 1.6 logits, the top-5 set changed for 69 of 120 queries between batch 1 and
# batch 32). One pair per run keeps every score independent and reproducible.
SCORE_BATCH = 1


@dataclass(frozen=True, slots=True)
class RerankerSpec:
    name: str
    model_id: str
    revision: str  # the model repository commit the weights come from
    onnx_file: str
    source: str  # the upstream model and its licence holder
    max_length: int = 512


MMINILM = RerankerSpec(
    name="mmarco-mminilmv2-l12-qint8",
    model_id="cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
    revision="1427fd652930e4ba29e8149678df786c240d8825",
    # The host CPU (Tiger Lake) has AVX-512 VNNI, the variant this file targets.
    onnx_file="onnx/model_qint8_avx512_vnni.onnx",
    source="cross-encoder/mmarco-mMiniLMv2-L12-H384-v1 (Apache-2.0)",
)
GTE = RerankerSpec(
    name="gte-multilingual-reranker-base-int8",
    model_id="onnx-community/gte-multilingual-reranker-base",
    revision="ee64367e35a2db0da46bb6497e13a18f8bd585cb",
    onnx_file="onnx/model_int8.onnx",
    source="Alibaba-NLP/gte-multilingual-reranker-base (Apache-2.0)",
)
BGE = RerankerSpec(
    name="bge-reranker-v2-m3-int8",
    model_id="onnx-community/bge-reranker-v2-m3-ONNX",
    revision="6f5ff65298512715a1e669753bc754d2bc8f367b",
    onnx_file="onnx/model_int8.onnx",
    source="BAAI/bge-reranker-v2-m3 (Apache-2.0)",
)
# Smallest first: the bake-off downloads them in this order, one at a time.
RERANKERS: dict[str, RerankerSpec] = {s.name: s for s in (MMINILM, GTE, BGE)}


class OnnxReranker:
    """A cross-encoder in onnxruntime: tokenizer.json + one ONNX graph."""

    def __init__(self, spec: RerankerSpec, model_dir: Path, threads: int = 2) -> None:
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.spec = spec
        self._tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self._tokenizer.enable_truncation(max_length=spec.max_length)
        pad = next(
            (t for t in PAD_TOKENS if self._tokenizer.token_to_id(t) is not None), None
        )
        if pad is None:
            raise ValueError(f"{spec.name}: the tokenizer has no pad token")
        self._tokenizer.enable_padding(
            pad_id=self._tokenizer.token_to_id(pad), pad_token=pad
        )
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        self._session = ort.InferenceSession(
            str(model_dir / spec.onnx_file),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        self._inputs = {i.name for i in self._session.get_inputs()}

    def score(
        self, query: str, docs: Sequence[str], batch: int = SCORE_BATCH
    ) -> Scores:
        """One logit per document, in the order given."""
        out: list[Scores] = []
        for start in range(0, len(docs), batch):
            out.append(self._score_batch(query, docs[start : start + batch]))
        if not out:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(out)

    def _score_batch(self, query: str, docs: Sequence[str]) -> Scores:
        encodings = self._tokenizer.encode_batch([(query, d) for d in docs])
        ids = np.array([e.ids for e in encodings], dtype=np.int64)
        feeds = {
            "input_ids": ids,
            "attention_mask": np.array(
                [e.attention_mask for e in encodings], dtype=np.int64
            ),
        }
        if "token_type_ids" in self._inputs:
            feeds["token_type_ids"] = np.array(
                [e.type_ids for e in encodings], dtype=np.int64
            )
        logits = np.asarray(self._session.run(None, feeds)[0], dtype=np.float32)
        if logits.ndim == 2 and logits.shape[1] == 1:
            logits = logits[:, 0]
        if logits.shape != (len(docs),):
            raise ValueError(f"{self.spec.name}: logits shape {logits.shape}")
        return logits


def load_reranker(name: str, threads: int = 2) -> OnnxReranker:
    """The named reranker, its files fetched under the disk guard if missing."""
    from fashioncs.retrieval.models import model_dir

    spec = RERANKERS[name]
    return OnnxReranker(spec, model_dir(spec), threads=threads)


def configured_reranker(name: str | None) -> OnnxReranker | None:
    """The reranker ``FASHIONCS_RERANKER`` names, or None when it is unset.

    The one reader of the flag: the serving assembly (not built yet) passes the
    result to ``Retriever``. The Tier 1 gate scores ``candidates`` plus fusion and
    never applies a reranker; ``fashioncs eval rerank-bakeoff`` measures one.
    """
    return None if name is None else load_reranker(name)
