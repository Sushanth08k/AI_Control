from __future__ import annotations

import time
import re
from email.utils import parsedate_to_datetime
from typing import List, Optional, Tuple
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from ...file_connector import ExtractedContentUnit
from ..evidence import (
    EvidenceAtom,
    EvidenceProvenance,
    EvidenceSourceRole,
    EvidenceType,
    SpeechAct,
)
from ..speech_acts import SpeechActClassifier
from .governance import EvidenceResult, EvidenceTask, GovernanceController
from .llm_client import CachedLLMClient

ENTITY_ID_RE = re.compile(
    r"\b(?:ARC-\d{4}-\d+|VULN-\d+|V-\d+|ACC-\d+|LH-\d+|TKT-\d+)\b",
    re.IGNORECASE,
)


def _normalize_email_date(value: Optional[str]) -> Optional[str]:
    if not value:
        return None
    try:
        return parsedate_to_datetime(value).isoformat()
    except (TypeError, ValueError, OverflowError):
        return None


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
        matching_chunks = [
            chunk
            for chunk in source_chunks
            if chunk.document_id == atom.provenance.document_id
            and chunk.content_unit_id == atom.provenance.fragment_id
        ]
        if not matching_chunks or not any(quote == c.extracted_text.strip() for c in matching_chunks):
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
        except ValueError as exc:
            self.governance.record_step(
                "document_agent",
                "hybrid_retrieve",
                query,
                task.entity_id,
                f"retrieval_error:{exc}",
                decision="retrieval_error",
            )
            return EvidenceResult(
                task_id=task.task_id,
                agent_name="document_agent",
                errors=[f"TF-IDF retrieval failed: {exc}"],
            )

        ranked = sorted(
            zip(chunks, sims),
            key=lambda pair: (
                1 if self._is_exact_entity_match(task.entity_id, pair[0]) else 0,
                float(pair[1]),
            ),
            reverse=True,
        )[: max(0, top_k)]

        atoms: List[EvidenceAtom] = []
        for chunk, sim in ranked:
            exact_match, source_entity_id, mapping = self._entity_association(task.entity_id, chunk)
            if task.entity_id != "*" and not exact_match and float(sim) < 0.08:
                continue
            self.governance.check_permission("document_agent", "speech_act_classify")
            s_act, s_conf, _ = self.speech_classifier.classify(chunk.extracted_text)
            ev_type = (
                EvidenceType.ACKNOWLEDGEMENT
                if s_act == SpeechAct.ACKNOWLEDGEMENT
                else (EvidenceType.ATTESTATION if s_act == SpeechAct.APPROVAL else EvidenceType.ASSERTION)
            )
            try:
                source_role = EvidenceSourceRole(chunk.source_role)
            except ValueError:
                source_role = EvidenceSourceRole.UNKNOWN
            atom = EvidenceAtom(
                requirement_id=task.requirement_id,
                entity_id=task.entity_id if exact_match or task.entity_id == "*" else "UNKNOWN_ENTITY",
                attribute="document_evidence",
                value=s_act.value,
                event_time=_normalize_email_date(chunk.email_date),
                source_id=chunk.document_name,
                aspect=task.aspect,
                evidence_type=ev_type,
                speech_act=s_act,
                source_role=source_role,
                provenance=EvidenceProvenance(
                    source_id=chunk.document_name,
                    source_path=chunk.source_path,
                    source_type=chunk.file_type,
                    source_role=source_role,
                    actor=chunk.email_sender,
                    actor_role=chunk.actor_role,
                    authority_level=chunk.authority_level,
                    scope_id=chunk.source_scope,
                    document_id=chunk.document_id,
                    fragment_id=chunk.content_unit_id,
                    source_entity_id=source_entity_id,
                    entity_mapping=mapping,
                    page_number=chunk.page_number,
                    line_number=chunk.line_number,
                    quote=chunk.extracted_text,
                    retrieval_score=round(float(sim), 6),
                    extraction_method=chunk.extraction_method,
                    validation_status="entity_matched" if exact_match else "entity_unassociated",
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

    @staticmethod
    def _entity_association(
        target_entity_id: str,
        chunk: ExtractedContentUnit,
    ) -> Tuple[bool, Optional[str], Optional[str]]:
        if target_entity_id == "*":
            return True, None, "wildcard_task"

        target = target_entity_id.strip().upper()
        declared = {value.strip().upper() for value in chunk.applicable_entities if value.strip()}
        if target in declared:
            return True, None, "registered_source_scope"

        source_entities = {
            match.group(0).upper()
            for match in ENTITY_ID_RE.finditer(chunk.extracted_text)
        }
        if source_entities == {target}:
            return True, target, "exact_identifier"
        if target in source_entities:
            return False, target, None
        source_entity = next(iter(source_entities)) if len(source_entities) == 1 else None
        return False, source_entity, None

    @classmethod
    def _is_exact_entity_match(cls, target_entity_id: str, chunk: ExtractedContentUnit) -> bool:
        return cls._entity_association(target_entity_id, chunk)[0]
