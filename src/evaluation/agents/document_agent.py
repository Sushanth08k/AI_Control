from __future__ import annotations

import time
from typing import List, Optional, Tuple
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from ...file_connector import ExtractedContentUnit
from ..evidence import EvidenceAtom, EvidenceProvenance, EvidenceType, SpeechAct
from ..speech_acts import SpeechActClassifier
from .governance import EvidenceResult, EvidenceTask, GovernanceController
from .llm_client import CachedLLMClient


class DocumentEvidenceAgent:
    """Hybrid retrieval + speech-act typing + strict verbatim grounding checks."""

    def __init__(
        self,
        governance: GovernanceController,
        speech_classifier: Optional[SpeechActClassifier] = None,
        llm_client: Optional[CachedLLMClient] = None,
    ) -> None:
        self.governance = governance
        self.llm_client = llm_client
        if speech_classifier is not None:
            self.speech_classifier = speech_classifier
        elif llm_client is not None:
            self.speech_classifier = SpeechActClassifier(
                mode="hybrid",
                llm_fn=self._llm_classify,
            )
        else:
            self.speech_classifier = SpeechActClassifier(mode="rules")

    def _llm_classify(self, text: str) -> Tuple[SpeechAct, float]:
        import json as _json
        assert self.llm_client is not None
        prompt = f"classify_speech_act\nTEXT:\n{text}"
        raw, from_cache, _ = self.llm_client.complete(prompt)
        parsed = _json.loads(raw)
        act_str = str(parsed.get("speech_act", "unknown")).lower()
        conf = float(parsed.get("confidence", 0.5))
        try:
            act = SpeechAct(act_str)
        except ValueError:
            act = SpeechAct.UNKNOWN
        tok_est = len(prompt.split()) + len(raw.split())
        self.governance.record_step(
            "document_agent",
            "speech_act_classify",
            prompt,
            text[:80],
            raw,
            model_version=self.llm_client.model_name,
            tokens=tok_est,
            decision="from_cache" if from_cache else "replay_or_live",
        )
        return act, conf

    @staticmethod
    def verify_grounding(atom: EvidenceAtom, source_chunks: List[ExtractedContentUnit]) -> Tuple[bool, Optional[str]]:
        quote = (atom.provenance.quote or "").strip()
        if not quote:
            return False, "Missing verbatim quote in atom provenance."
        if not any(quote in c.extracted_text for c in source_chunks):
            return False, "Fabricated quote: quote does not appear verbatim in any source chunk."
        if atom.speech_act == SpeechAct.APPROVAL:
            low_q = quote.lower()
            if any(bad in low_q for bad in ("not an approval", "acknowledgement", "will review", "pending", "subject to")):
                return False, "Grounding check rejected APPROVAL: quote contains non-approval or conditional caveat."
        return True, None

    def retrieve_and_type(
        self,
        task: EvidenceTask,
        chunks: List[ExtractedContentUnit],
        top_k: int = 3,
    ) -> EvidenceResult:
        self.governance.check_permission("document_agent", "hybrid_retrieve")
        t0 = time.perf_counter()

        if not chunks:
            self.governance.record_step(
                "document_agent", "hybrid_retrieve", task.description, task.entity_id, "0 chunks",
                latency_ms=(time.perf_counter() - t0) * 1000,
            )
            return EvidenceResult(task_id=task.task_id, agent_name="document_agent", atoms=[])

        query = f"{task.entity_id} {task.description}"
        texts = [c.extracted_text for c in chunks]
        try:
            vec = TfidfVectorizer(stop_words="english")
            mat = vec.fit_transform([query] + texts)
            sims = cosine_similarity(mat[0:1], mat[1:])[0]
        except Exception:
            sims = [0.0] * len(chunks)

        ranked = sorted(
            zip(chunks, sims),
            key=lambda pair: (1 if task.entity_id.lower() in pair[0].extracted_text.lower() else 0, pair[1]),
            reverse=True,
        )[:top_k]

        atoms: List[EvidenceAtom] = []
        for chunk, sim in ranked:
            if task.entity_id != "*" and task.entity_id.lower() not in chunk.extracted_text.lower() and sim < 0.08:
                continue
            self.governance.check_permission("document_agent", "speech_act_classify")
            s_act, s_conf, _ = self.speech_classifier.classify(chunk.extracted_text)
            ev_type = (
                EvidenceType.ACKNOWLEDGEMENT
                if s_act == SpeechAct.ACKNOWLEDGEMENT
                else (EvidenceType.ATTESTATION if s_act == SpeechAct.APPROVAL else EvidenceType.ASSERTION)
            )
            atom = EvidenceAtom(
                entity_id=task.entity_id,
                attribute="document_evidence",
                value=s_act.value,
                event_time=chunk.email_date,
                source_id=chunk.document_name,
                aspect=task.aspect,
                evidence_type=ev_type,
                speech_act=s_act,
                provenance=EvidenceProvenance(
                    source_id=chunk.document_name,
                    document_id=chunk.document_id,
                    fragment_id=chunk.content_unit_id,
                    page_number=chunk.page_number,
                    line_number=chunk.line_number,
                    quote=chunk.extracted_text,
                ),
                reliability=round(float(s_conf), 3),
            )
            ok_g, g_err = self.verify_grounding(atom, chunks)
            if ok_g:
                atoms.append(atom)
            else:
                self.governance.record_step(
                    "document_agent",
                    "speech_act_classify",
                    chunk.extracted_text[:80],
                    task.entity_id,
                    g_err or "grounding_rejected",
                    decision="rejected",
                )

        self.governance.record_step(
            "document_agent", "hybrid_retrieve", query, task.entity_id, f"{len(atoms)} atoms",
            latency_ms=(time.perf_counter() - t0) * 1000,
        )
        return EvidenceResult(task_id=task.task_id, agent_name="document_agent", atoms=atoms)
