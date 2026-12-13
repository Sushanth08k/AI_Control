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
from ..speech_acts import SpeechActClassifier, strip_quoted_replies
from .governance import EvidenceResult, EvidenceTask, GovernanceController
from .llm_client import (
    CachedLLMClient,
    DocumentInterpretation,
    GeminiLLMClient,
    GeminiOperationError,
)

ENTITY_ID_RE = re.compile(
    r"\b(?:ARC-\d{4}-\d+|VULN-\d+|V-\d+|ACC-\d+|LH-\d+|TKT-\d+)\b",
    re.IGNORECASE,
)
PROCEDURE_APPROVAL_RE = re.compile(
    r"\b(?:must|shall|should|required|requires|need(?:s)? to)\b.{0,80}"
    r"\b(?:approve|approval|authorize|authorization)\b|"
    r"\b(?:approval|authorization)\b.{0,80}\b(?:required|must be obtained)\b",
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
        llm_client: Optional[GeminiLLMClient | CachedLLMClient] = None,
    ) -> None:
        self.governance = governance
        self.llm_client = llm_client
        if speech_classifier is not None:
            self.speech_classifier = speech_classifier
        else:
            self.speech_classifier = SpeechActClassifier(mode="rules")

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
        if not matching_chunks or not any(quote in c.extracted_text for c in matching_chunks):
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
        errors: List[str] = []
        for chunk, sim in ranked:
            exact_match, source_entity_id, mapping = self._entity_association(task.entity_id, chunk)
            if task.entity_id != "*" and not exact_match and float(sim) < 0.08:
                continue
            if not strip_quoted_replies(chunk.extracted_text):
                continue
            self.governance.check_permission("document_agent", "speech_act_classify")
            interpreted: Optional[DocumentInterpretation] = None
            if isinstance(self.llm_client, GeminiLLMClient):
                prompt = self._document_prompt(task, chunk, source_entity_id, exact_match)
                try:
                    response = self.llm_client.interpret_document(prompt)
                    interpreted = response.data
                    if (
                        interpreted.requirement_id != task.requirement_id
                        or interpreted.source_id != chunk.document_id
                        or interpreted.source_entity_id != source_entity_id
                    ):
                        self.llm_client.record_validation_failure()
                        errors.append(
                            f"Gemini document interpretation identity mismatch for {chunk.document_name}."
                        )
                        continue
                    expected_match = task.entity_id if exact_match and task.entity_id != "*" else None
                    if interpreted.matched_entity_id != expected_match:
                        self.llm_client.record_validation_failure()
                        errors.append(
                            f"Gemini document interpretation entity association mismatch for {chunk.document_name}."
                        )
                        continue
                    if not interpreted.exact_quote or interpreted.exact_quote not in chunk.extracted_text:
                        self.llm_client.record_validation_failure()
                        errors.append(
                            f"Gemini document interpretation quote was not grounded for {chunk.document_name}."
                        )
                        continue
                    s_act = SpeechAct(interpreted.speech_act)
                    s_conf = interpreted.confidence
                except GeminiOperationError as exc:
                    errors.append(f"Gemini document interpretation failed ({exc.code}).")
                    self.governance.record_step(
                        "document_agent",
                        "speech_act_classify",
                        "gemini_document_interpretation",
                        chunk.document_id,
                        exc.code,
                        model_version=self.llm_client.model_name,
                        decision="model_operation_failed",
                    )
                    continue
                except ValueError:
                    self.llm_client.record_validation_failure()
                    errors.append(
                        f"Gemini document interpretation returned an unsupported speech act for {chunk.document_name}."
                    )
                    continue
            else:
                s_act, s_conf, _ = self.speech_classifier.classify(chunk.extracted_text)

            expected_evidence_type = {
                SpeechAct.APPROVAL: "attestation",
                SpeechAct.ACKNOWLEDGEMENT: "acknowledgement",
                SpeechAct.OBSERVATION: "observation",
            }.get(s_act, "assertion")
            if interpreted and interpreted.evidence_type != expected_evidence_type:
                self.llm_client.record_validation_failure()
                errors.append(
                    f"Gemini document interpretation evidence type mismatch for {chunk.document_name}."
                )
                continue

            rule_act, rule_conf, _ = SpeechActClassifier(mode="rules").classify(
                chunk.extracted_text
            )
            if (
                s_act == SpeechAct.APPROVAL
                and rule_act
                in (
                    SpeechAct.ACKNOWLEDGEMENT,
                    SpeechAct.CONDITIONAL_CONSENT,
                    SpeechAct.DENIAL,
                    SpeechAct.REQUEST,
                )
            ):
                s_act = rule_act
                s_conf = rule_conf

            if chunk.source_role in ("policy", "procedure") and s_act == SpeechAct.APPROVAL:
                s_act = SpeechAct.OBSERVATION
            if (
                s_act == SpeechAct.APPROVAL
                and PROCEDURE_APPROVAL_RE.search(strip_quoted_replies(chunk.extracted_text))
            ):
                s_act = SpeechAct.OBSERVATION
            ev_type = {
                SpeechAct.APPROVAL: EvidenceType.ATTESTATION,
                SpeechAct.ACKNOWLEDGEMENT: EvidenceType.ACKNOWLEDGEMENT,
                SpeechAct.OBSERVATION: EvidenceType.OBSERVATION,
            }.get(s_act, EvidenceType.ASSERTION)
            try:
                source_role = EvidenceSourceRole(chunk.source_role)
            except ValueError:
                source_role = EvidenceSourceRole.UNKNOWN
            event_time = _normalize_email_date(chunk.email_date)
            if (
                not event_time
                and interpreted
                and interpreted.event_time
                and interpreted.event_time in chunk.extracted_text
            ):
                event_time = interpreted.event_time
            atom = EvidenceAtom(
                requirement_id=task.requirement_id,
                entity_id=task.entity_id if exact_match or task.entity_id == "*" else "UNKNOWN_ENTITY",
                attribute="document_evidence",
                value=(interpreted.event or s_act.value) if interpreted else s_act.value,
                event_time=event_time,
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
                    actor=(interpreted.actor if interpreted and interpreted.actor else chunk.email_sender),
                    actor_role=chunk.actor_role,
                    authority_level=chunk.authority_level,
                    scope_id=chunk.source_scope,
                    document_id=chunk.document_id,
                    fragment_id=chunk.content_unit_id,
                    source_entity_id=source_entity_id,
                    entity_mapping=mapping,
                    page_number=chunk.page_number,
                    line_number=chunk.line_number,
                    quote=interpreted.exact_quote if interpreted else chunk.extracted_text,
                    retrieval_score=round(float(sim), 6),
                    extraction_method=chunk.extraction_method,
                    validation_status="entity_matched" if exact_match else "entity_unassociated",
                    semantic_interpretation=(
                        {
                            "requirement_id": interpreted.requirement_id,
                            "source_id": interpreted.source_id,
                            "source_entity_id": interpreted.source_entity_id,
                            "matched_entity_id": interpreted.matched_entity_id,
                            "model_evidence_type": interpreted.evidence_type,
                            "model_speech_act": interpreted.speech_act,
                            "effective_speech_act": s_act.value,
                            "actor": interpreted.actor,
                            "target": interpreted.target,
                            "event": interpreted.event,
                            "event_time": event_time,
                            "conditions": interpreted.conditions,
                            "confidence": interpreted.confidence,
                            "uncertainty_reasons": interpreted.uncertainty_reasons,
                        }
                        if interpreted
                        else None
                    ),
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
        return EvidenceResult(
            task_id=task.task_id,
            agent_name="document_agent",
            atoms=atoms,
            errors=errors,
        )

    @staticmethod
    def _document_prompt(
        task: EvidenceTask,
        chunk: ExtractedContentUnit,
        source_entity_id: Optional[str],
        exact_match: bool,
    ) -> str:
        matched_entity = task.entity_id if exact_match and task.entity_id != "*" else "null"
        primary_text = strip_quoted_replies(chunk.extracted_text)
        return (
            "Interpret this evidence passage for the stated requirement. Return only the required "
            "structured response. Classify the speech act as approval, denial, request, "
            "acknowledgement, conditional_consent, observation, or unknown. A procedure describing "
            "an approval requirement is not evidence that approval occurred. Do not infer identity "
            "from retrieval relevance. Use the exact source and requirement IDs provided; quote "
            "only verbatim supporting text. Preserve the source entity ID exactly, or null if none.\n"
            f"requirement_id={task.requirement_id}\n"
            f"target_entity_id={task.entity_id}\n"
            f"source_id={chunk.document_id}\n"
            f"source_entity_id={source_entity_id or 'null'}\n"
            f"matched_entity_id={matched_entity}\n"
            f"source_role={chunk.source_role}\n"
            f"requirement={task.description}\n"
            f"passage:\n{primary_text}"
        )

    @staticmethod
    def _entity_association(
        target_entity_id: str,
        chunk: ExtractedContentUnit,
    ) -> Tuple[bool, Optional[str], Optional[str]]:
        if target_entity_id == "*":
            return True, None, "wildcard_task"

        target = target_entity_id.strip().upper()
        primary_text = strip_quoted_replies(chunk.extracted_text)
        source_entities = {
            match.group(0).upper()
            for match in ENTITY_ID_RE.finditer(primary_text)
        }
        if source_entities:
            if source_entities == {target}:
                return True, target, "exact_identifier"
            source_entity = next(iter(source_entities)) if len(source_entities) == 1 else None
            return False, source_entity, None

        declared = {value.strip().upper() for value in chunk.applicable_entities if value.strip()}
        if target in declared:
            return True, None, "registered_source_scope"
        return False, None, None

    @classmethod
    def _is_exact_entity_match(cls, target_entity_id: str, chunk: ExtractedContentUnit) -> bool:
        return cls._entity_association(target_entity_id, chunk)[0]
