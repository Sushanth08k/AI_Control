"""Offline sentence similarity. Never fetch weights or transmit source text."""
import logging
import os
from functools import lru_cache
from pathlib import Path

import numpy as np

from .taxonomy import EmbeddingProvider


@lru_cache(maxsize=1)
def _load_model(folder):
    import onnxruntime as ort
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
    tokenizer.enable_truncation(max_length=256)
    # CPU only, one thread, no memory arena: keeps the footprint small on low-RAM laptops.
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.enable_cpu_mem_arena = False
    model = ort.InferenceSession(str(folder / "model.onnx"), options,
                                 providers=["CPUExecutionProvider"])
    return tokenizer, model


class LocalMiniLM(EmbeddingProvider):
    def __init__(self, folder):
        self.tokenizer, self.model = _load_model(folder)
        self.inputs = [item.name for item in self.model.get_inputs()]
        # Keep document text local to this pipeline instance.
        self.vector = lru_cache(maxsize=512)(self._encode)
        self.vector("model check")

    def _encode(self, text):
        tokens = self.tokenizer.encode(text)
        fields = dict(input_ids=tokens.ids, attention_mask=tokens.attention_mask,
                      token_type_ids=tokens.type_ids)
        feed = {k: np.asarray([fields[k]], dtype=np.int64) for k in self.inputs}
        hidden = self.model.run(None, feed)[0][0]
        pooled = np.average(hidden, axis=0, weights=tokens.attention_mask)
        return pooled / max(np.linalg.norm(pooled), 1e-9)

    def encode_batch(self, texts, batch_size=8):
        """Encode in small padded batches (CPU); returns unit-normalised rows."""
        out = []
        for i in range(0, len(texts), batch_size):
            chunk = list(texts[i:i + batch_size])
            encs = self.tokenizer.encode_batch(chunk)
            width = max(len(e.ids) for e in encs)
            def pad(rows):
                return np.asarray([r + [0] * (width - len(r)) for r in rows], dtype=np.int64)
            fields = dict(input_ids=pad([e.ids for e in encs]), attention_mask=pad([e.attention_mask for e in encs]),
                          token_type_ids=pad([e.type_ids for e in encs]))
            hidden = self.model.run(None, {k: fields[k] for k in self.inputs})[0]
            mask = fields["attention_mask"][..., None].astype(np.float32)
            pooled = (hidden * mask).sum(axis=1) / np.maximum(mask.sum(axis=1), 1e-9)
            out.append(pooled / np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-9))
        return np.vstack(out) if out else np.zeros((0, 384), dtype=np.float32)

    def similarity(self, text_a, text_b):
        return float(np.clip(self.vector(text_a) @ self.vector(text_b), 0, 1))


def _configured_dir():
    """CONTROL_MINILM_DIR from the environment, else from the project's .env file."""
    if os.getenv("CONTROL_MINILM_DIR"):
        return os.getenv("CONTROL_MINILM_DIR")
    env = Path(__file__).resolve().parents[1] / ".env"
    if env.is_file():
        for line in env.read_text(encoding="utf-8", errors="ignore").splitlines():
            key, _, value = line.partition("=")
            if key.strip() == "CONTROL_MINILM_DIR" and value.strip():
                return value.strip().strip('"')
    return None


def local_provider():
    default = Path.home() / ".cache/chroma/onnx_models/all-MiniLM-L6-v2/onnx"
    folder = Path(_configured_dir() or str(default))
    if os.getenv("CONTROL_EMBEDDINGS", "auto").lower() in {"off", "0", "false"}:
        return None
    if not (folder / "model.onnx").is_file():
        return None
    try:
        return LocalMiniLM(folder)
    except Exception as exc:
        logging.getLogger(__name__).warning("Local MiniLM unavailable (%s), using lexical matching",
                                            type(exc).__name__)
        return None
