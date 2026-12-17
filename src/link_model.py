"""Inference only. Fit models offline with python -m bench.train_links."""
import json
import math
from functools import lru_cache
from pathlib import Path

from .linguistics import content_stems

TIME_UNITS = {unit + suffix for unit in ("hour", "day", "week", "month", "quarter", "year")
              for suffix in ("", "s")}


@lru_cache(maxsize=1)
def parameters():
    return json.loads(Path(__file__).with_name("link_weights.json").read_text(encoding="utf8"))


def features(source, target, relation, provider):
    # Sharing a time unit is not evidence of sharing an activity.
    left = content_stems(source.text, TIME_UNITS)
    right = content_stems(target.text, TIME_UNITS)
    common = left & right
    fields = {
        "overlap": len(common) / max(1, min(len(left), len(right))),
        "jaccard": len(common) / max(1, len(left | right)),
        "same_section": int(bool(source.section_id) and source.section_id == target.section_id),
        "proximity": 1 / (1 + abs(source.order_index - target.order_index)),
        "typed": int(bool(relation) and not relation.startswith("general:")),
        "general": int(bool(relation) and relation.startswith("general:")),
        "reference": int(bool(target.section_number) and
                         f"section:{target.section_number}" in (source.ref_targets or [])),
    }
    if provider is not None:
        try:
            sim = float(provider.similarity(source.text, target.text))
            if math.isfinite(sim):
                fields["cosine"] = sim
        except (RuntimeError, ValueError, TypeError, OSError):
            pass
    return fields


def predict(source, target, relation, provider):
    values = features(source, target, relation, provider)
    mode = "semantic" if "cosine" in values else "lexical"
    model = parameters()[mode]
    terms = {k: v * model["weights"][k] for k, v in values.items()}
    logit = model["intercept"] + sum(terms.values())
    probability = 1 / (1 + math.exp(-logit))
    trace = [f"learned_link={mode}", f"model_score={probability:.5f}",
             f"intercept={model['intercept']:.5f}"]
    trace.extend(f"{k}={v:.4f} contribution={terms[k]:+.5f}" for k, v in values.items())
    return probability, trace
