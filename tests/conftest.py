"""Test-suite defaults.

The suite runs without the local MiniLM embedding model unless RUN_EMBEDDING_TESTS=1.
Loading the ONNX model into every pipeline roughly doubles the run time and, on a
machine with little free memory, pushes it into swapping (tens of minutes). The
word-shape similarity fallback is exercised instead; it is the same code path the
pipeline uses whenever the model is not installed.

    RUN_EMBEDDING_TESTS=1 pytest     # also run with MiniLM embeddings

Tests also use a temporary document library, never the user's .control_store/.
"""
import os

import pytest

if os.environ.get("RUN_EMBEDDING_TESTS") != "1":
    os.environ.setdefault("CONTROL_EMBEDDINGS", "off")


@pytest.fixture(autouse=True, scope="session")
def _private_document_library(tmp_path_factory):
    """Keep tests (and the app they render) out of the user's saved document library."""
    mp = pytest.MonkeyPatch()
    mp.setenv("AI_CONTROL_STORE", str(tmp_path_factory.mktemp("document_library")))
    yield
    mp.undo()
