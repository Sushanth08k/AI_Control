from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Optional

from .governance import sha256_text


class CachedLLMClient:
    """Temperature-0 disk-cached LLM client supporting deterministic offline replay."""

    def __init__(
        self,
        cache_dir: str | Path = "data/llm_cache",
        model_name: str = "deterministic-replay",
        backend_fn: Optional[Callable[[str], str]] = None,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.model_name = model_name
        self.backend_fn = backend_fn

    def complete(self, prompt: str) -> tuple[str, bool, str]:
        """Returns (response_text, from_cache, prompt_hash)."""
        p_hash = sha256_text(f"{self.model_name}::temp=0::{prompt}")
        cache_file = self.cache_dir / f"{p_hash}.json"
        if cache_file.exists():
            data = json.loads(cache_file.read_text(encoding="utf-8"))
            return data["response"], True, p_hash

        if self.backend_fn is None:
            raise RuntimeError(
                f"Offline cache miss for prompt hash {p_hash} and no live LLM backend configured."
            )

        resp = self.backend_fn(prompt)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(
            json.dumps({"model": self.model_name, "prompt_hash": p_hash, "response": resp}, indent=2),
            encoding="utf-8",
        )
        return resp, False, p_hash


def default_agent_backend(prompt: str) -> str:
    """Deterministic schema-constrained offline replay backend for M4 agents."""
    low = prompt.lower()
    if "generate_readonly_sql" in low:
        # Extract table, columns, entity_col, entity_id from structured prompt
        import re
        tbl_m = re.search(r"table=([a-zA-Z0-9_]+)", prompt)
        cols_m = re.search(r"columns=([^\n]+)", prompt)
        ecol_m = re.search(r"entity_col=([a-zA-Z0-9_]+)", prompt)
        eid_m = re.search(r"entity_id=([^\s\n]+)", prompt)
        tbl = tbl_m.group(1) if tbl_m else "records"
        cols = cols_m.group(1).strip() if cols_m else "*"
        ecol = ecol_m.group(1) if ecol_m else "entity_id"
        eid = eid_m.group(1) if eid_m else "*"
        if eid == "*":
            sql = f"SELECT {cols} FROM {tbl} LIMIT 100"
            cc = f"SELECT {cols} FROM {tbl} LIMIT 100"
        else:
            sql = f"SELECT {cols} FROM {tbl} WHERE {ecol} = '{eid}' LIMIT 10"
            cc = f"SELECT {cols} FROM {tbl} WHERE {ecol} = '{eid}' LIMIT 10"
        return json.dumps({"sql": sql, "cross_check_sql": cc})

    if "classify_speech_act" in low:
        from ..speech_acts import SpeechActClassifier
        body = prompt.split("TEXT:\n", 1)[-1] if "TEXT:\n" in prompt else prompt
        clf = SpeechActClassifier(mode="rules")
        act, conf, _ = clf.classify(body)
        # Handle subtle paraphrases that simple rules might mark UNKNOWN/OBSERVATION
        if act.value in ("unknown", "observation"):
            b_low = body.lower()
            if any(k in b_low for k in ("sign off", "signed off", "authorize", "authorized", "waiver granted", "ok to proceed", "greenlight")):
                if not any(neg in b_low for neg in ("cannot", "not ", "pending", "once ", "subject to", "until ")):
                    return json.dumps({"speech_act": "approval", "confidence": 0.85})
            if any(k in b_low for k in ("noted", "logged", "receipt", "on my radar", "will take a look", "circling back")):
                return json.dumps({"speech_act": "acknowledgement", "confidence": 0.85})
            if any(k in b_low for k in ("only if", "as long as", "contingent", "provided we", "on condition")):
                return json.dumps({"speech_act": "conditional_consent", "confidence": 0.85})
        return json.dumps({"speech_act": act.value, "confidence": conf})

    # Proof narration
    if "summarize this proof tree" in low:
        body = prompt.split(":\n", 1)[-1] if ":\n" in prompt else prompt
        return body.strip()

    return json.dumps({"status": "ok"})
