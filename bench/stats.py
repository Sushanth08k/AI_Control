from __future__ import annotations

import math
import random
from typing import Dict, List, Sequence, Tuple

from src.evaluation.evaluator import Verdict


def bootstrap_ci(
    values: Sequence[float],
    n_boot: int = 1000,
    seed: int = 42,
    alpha: float = 0.05,
) -> Tuple[float, float, float]:
    """Return (mean, ci_low, ci_high) via deterministic percentile bootstrap."""
    n = len(values)
    if n == 0:
        return 0.0, 0.0, 0.0
    rng = random.Random(seed)
    means: List[float] = []
    for _ in range(n_boot):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    lo_idx = max(0, int((alpha / 2.0) * n_boot))
    hi_idx = min(n_boot - 1, int((1.0 - alpha / 2.0) * n_boot))
    return round(sum(values) / n, 4), round(means[lo_idx], 4), round(means[hi_idx], 4)


def mcnemar_test(
    gold: Sequence[Verdict],
    pred_a: Sequence[Verdict],
    pred_b: Sequence[Verdict],
) -> Dict[str, float]:
    """Paired McNemar test comparing correctness of pred_a vs pred_b against gold."""
    b_count = 0  # a correct, b wrong
    c_count = 0  # a wrong, b correct
    for g, a, b in zip(gold, pred_a, pred_b):
        a_ok = a == g
        b_ok = b == g
        if a_ok and not b_ok:
            b_count += 1
        elif not a_ok and b_ok:
            c_count += 1

    n_disc = b_count + c_count
    if n_disc == 0:
        return {"b": 0, "c": 0, "chi2": 0.0, "p_value": 1.0}

    # Continuity-corrected McNemar chi2
    chi2 = ((abs(b_count - c_count) - 1.0) ** 2) / n_disc if abs(b_count - c_count) >= 1 else 0.0
    # 1-df chi-square survival function: erfc(sqrt(chi2 / 2))
    p_val = math.erfc(math.sqrt(chi2 / 2.0))
    return {
        "b_m4_correct_other_wrong": b_count,
        "c_m4_wrong_other_correct": c_count,
        "chi2": round(chi2, 4),
        "p_value": round(p_val, 6),
    }
