"""Test-suite defaults.

The suite runs without the local MiniLM embedding model unless RUN_EMBEDDING_TESTS=1.
Loading the ONNX model into every pipeline roughly doubles the run time and, on a
machine with little free memory, pushes it into swapping (tens of minutes). The
word-shape similarity fallback is exercised instead; it is the same code path the
pipeline uses whenever the model is not installed.

    RUN_EMBEDDING_TESTS=1 pytest     # also run with MiniLM embeddings
"""
import os

if os.environ.get("RUN_EMBEDDING_TESTS") != "1":
    os.environ.setdefault("CONTROL_EMBEDDINGS", "off")
