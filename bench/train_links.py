"""Fit interpretable association scorers on development data only."""
import csv
import hashlib
import json
import re
from pathlib import Path

from sklearn.linear_model import LogisticRegression

from src.associator import CrossContextAssociator
from src.link_model import features
from src.local_embeddings import local_provider
from .semantic_assoc_eval import _mk_frag

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets/dev/link_pairs.tsv"


def samples():
    with DATA.open(encoding="utf8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            a = _mk_frag("a", row["anchor"])
            b = _mk_frag("b", row["support"], sec="sec-1" if int(row["same_section"]) else "sec-2")
            b.order_index = int(row["gap"])
            b.ref_targets = ["section:" + n for n in re.findall(r"Section (\d+)", b.text)]
            yield b, a, int(row["label"])


def main():
    provider = local_provider()
    if provider is None:
        raise RuntimeError("Enable local MiniLM to fit both model variants.")
    engine = CrossContextAssociator()
    pairs = list(samples())
    models = {"examples": len(pairs), "positives": sum(y for _, _, y in pairs),
              "data_sha256": hashlib.sha256(DATA.read_bytes()).hexdigest()}
    for mode, encoder in (("lexical", None), ("semantic", provider)):
        vectors, labels = [], []
        for f, a, y in pairs:
            pair = (engine._detect_semantic_pair(f, a) or engine._detect_taxonomy_relation(f, a)
                    or engine._detect_general_support_relation(f, a))
            values = features(f, a, pair[0] if pair else "", encoder)
            assert ("cosine" in values) == (encoder is not None)
            vectors.append(list(values.values()))
            labels.append(y)
        fit = LogisticRegression(max_iter=1000).fit(vectors, labels)
        models[mode] = {"intercept": float(fit.intercept_[0]),
                        "weights": dict(zip(values, fit.coef_[0].tolist()))}
    text = json.dumps(models, indent=2)
    (ROOT / "src/link_weights.json").write_text(text + "\n", encoding="utf8")
    print(text)


if __name__ == "__main__":
    main()
