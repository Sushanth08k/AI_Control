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
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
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

    def similarity(self, text_a, text_b):
        return float(np.clip(self.vector(text_a) @ self.vector(text_b), 0, 1))


def local_provider():
    default = Path.home() / ".cache/chroma/onnx_models/all-MiniLM-L6-v2/onnx"
    folder = Path(os.getenv("CONTROL_MINILM_DIR", str(default)))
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
