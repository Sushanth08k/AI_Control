from __future__ import annotations

import re
from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Tuple

from pydantic import BaseModel, Field
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .models import MappingStatus, TerminologyMapping


class TaxonomyConcept(BaseModel):
    concept_id: str
    canonical_term: str
    definition: str
    synonyms: List[str] = Field(default_factory=list)
    related_concepts: List[str] = Field(default_factory=list)
    category: str
    context_keywords: List[str] = Field(default_factory=list)
    excluded_context_keywords: List[str] = Field(default_factory=list)
    taxonomy_version: str = "1.0.0"


class DomainTaxonomy(BaseModel):
    version: str = "1.0.0"
    concepts: List[TaxonomyConcept] = Field(default_factory=list)


def default_banking_taxonomy() -> DomainTaxonomy:
    return DomainTaxonomy(
        version="1.0.0",
        concepts=[
            TaxonomyConcept(
                concept_id="TAX-001",
                canonical_term="Data assets",
                definition="Organizational information, records, databases, or data repositories subject to governance.",
                synonyms=["information assets", "digital assets", "data repositories", "information resources"],
                related_concepts=["TAX-007"],
                category="Asset Management",
                context_keywords=["data", "information", "asset", "classification", "database", "backup"],
            ),
            TaxonomyConcept(
                concept_id="TAX-002",
                canonical_term="Vulnerability",
                definition="A security weakness or flaw in a system or application that could be exploited.",
                synonyms=["security weakness", "security flaw", "exposure", "software flaw"],
                related_concepts=["TAX-003", "TAX-004"],
                category="Vulnerability Management",
                context_keywords=["security", "patch", "scan", "severity", "exploit", "remediation"],
            ),
            TaxonomyConcept(
                concept_id="TAX-003",
                canonical_term="Remediation SLA",
                definition="Maximum allowed timeframe for resolving an identified vulnerability or control deficiency.",
                synonyms=["remediation period", "remediation timeframe", "resolution deadline", "fix window"],
                related_concepts=["TAX-002", "TAX-004"],
                category="Vulnerability Management",
                context_keywords=["days", "hours", "deadline", "within", "remediation", "patch", "resolve"],
            ),
            TaxonomyConcept(
                concept_id="TAX-004",
                canonical_term="Remediation",
                definition="Corrective action taken to fix a control gap, failed backup, or security weakness.",
                synonyms=["corrective action", "mitigation action", "remediation action", "corrective measure"],
                related_concepts=["TAX-002", "TAX-003"],
                category="Control Operations",
                context_keywords=["failed", "gap", "corrective", "mitigate", "resolve", "fix"],
            ),
            TaxonomyConcept(
                concept_id="TAX-005",
                canonical_term="Approved exception",
                definition="A formally authorized compliance or policy deviation with governance approval.",
                synonyms=["authorized exception", "policy exception", "approved waiver", "governance exception"],
                related_concepts=[],
                category="Governance & Exceptions",
                context_keywords=["approval", "approved", "policy", "compliance", "written", "expiry", "head", "committee"],
                excluded_context_keywords=["runtime", "stack trace", "null pointer", "unhandled", "software crash"],
            ),
            TaxonomyConcept(
                concept_id="TAX-006",
                canonical_term="Technical exception",
                definition="A runtime software error or system fault during execution.",
                synonyms=["system exception", "runtime exception", "application exception", "error condition"],
                related_concepts=[],
                category="System Operations",
                context_keywords=["runtime", "stack", "crash", "error", "software", "code", "application"],
                excluded_context_keywords=["policy", "approval", "waiver", "compliance", "expiry"],
            ),
            TaxonomyConcept(
                concept_id="TAX-007",
                canonical_term="Access review",
                definition="Periodic or event-triggered verification of user and privileged account permissions.",
                synonyms=["entitlement review", "access recertification", "permission review", "privilege review"],
                related_concepts=["TAX-001", "TAX-008"],
                category="Identity & Access Management",
                context_keywords=["account", "access", "privileged", "permission", "user", "review"],
            ),
            TaxonomyConcept(
                concept_id="TAX-008",
                canonical_term="Privileged account",
                definition="An account with elevated administrative, database, or system-level permissions.",
                synonyms=["privileged database accounts", "elevated account", "administrative account", "admin account", "superuser account"],
                related_concepts=["TAX-007", "TAX-009"],
                category="Identity & Access Management",
                context_keywords=["privileged", "admin", "database", "elevated", "account", "access"],
            ),
            TaxonomyConcept(
                concept_id="TAX-009",
                canonical_term="Multi-factor authentication",
                definition="Authentication requiring two or more independent verification factors.",
                synonyms=["mfa", "two-factor authentication", "2fa", "strong authentication", "phishing-resistant mfa"],
                related_concepts=["TAX-008"],
                category="Identity & Access Management",
                context_keywords=["authentication", "login", "account", "user", "access", "mfa"],
            ),
            TaxonomyConcept(
                concept_id="TAX-010",
                canonical_term="Encryption",
                definition="Cryptographic protection of sensitive data at rest or in transit.",
                synonyms=["encrypted", "aes-256", "cryptographic protection", "data-at-rest encryption", "in-transit encryption"],
                related_concepts=["TAX-001"],
                category="Data Protection",
                context_keywords=["encrypt", "encrypted", "rest", "transit", "transferred", "stored", "backup", "data"],
            ),
            TaxonomyConcept(
                concept_id="TAX-011",
                canonical_term="Data retention",
                definition="Mandatory storage duration for records, backups, or audit logs before disposal.",
                synonyms=["retention period", "record retention", "log retention", "archival period", "retention schedule"],
                related_concepts=["TAX-012", "TAX-014"],
                category="Records & Retention",
                context_keywords=["retain", "retained", "retention", "days", "years", "copies", "records", "logs"],
            ),
            TaxonomyConcept(
                concept_id="TAX-012",
                canonical_term="Legal hold",
                definition="Mandatory suspension of record deletion due to litigation, investigation, or regulatory directive.",
                synonyms=["litigation hold", "preservation hold", "regulatory hold"],
                related_concepts=["TAX-011"],
                category="Records & Retention",
                context_keywords=["legal", "hold", "deleted", "deletion", "release", "investigation"],
            ),
            TaxonomyConcept(
                concept_id="TAX-013",
                canonical_term="Change approval",
                definition="Formal governance authorization required prior to production changes or policy exceptions.",
                synonyms=["written approval", "cab approval", "change authorization", "deployment approval"],
                related_concepts=["TAX-005"],
                category="Change & Governance",
                context_keywords=["approve", "approved", "approval", "change", "board", "written", "before"],
            ),
            TaxonomyConcept(
                concept_id="TAX-014",
                canonical_term="Audit trail",
                definition="Chronological record of security, access, or operational events maintained for verification.",
                synonyms=["audit log", "audit logs", "activity log", "backup logs", "documented evidence"],
                related_concepts=["TAX-011"],
                category="Monitoring & Audit",
                context_keywords=["log", "logs", "audit", "evidence", "record", "records", "trail"],
            ),
        ],
    )


class EmbeddingProvider(ABC):
    """Modular interface for optional dense semantic embeddings."""

    @abstractmethod
    def similarity(self, text_a: str, text_b: str) -> float:
        """Return cosine similarity in [0.0, 1.0]."""


class TerminologyNormalizer:
    """
    Hybrid taxonomy normalizer combining:
    1. Exact & synonym matching
    2. Lexical similarity (char n-gram TF-IDF)
    3. Optional embedding similarity (via modular EmbeddingProvider)
    4. Contextual validation against surrounding sentence/section
    """

    def __init__(
        self,
        taxonomy: Optional[DomainTaxonomy] = None,
        embedding_provider: Optional[EmbeddingProvider] = None,
        accept_threshold: float = 0.80,
        review_threshold: float = 0.68,
    ) -> None:
        self.taxonomy = taxonomy or default_banking_taxonomy()
        self.embedding_provider = embedding_provider
        self.accept_threshold = accept_threshold
        self.review_threshold = review_threshold

    def normalize_fragment(
        self,
        text: str,
        candidate_terms: Optional[List[str]] = None,
        section_title: Optional[str] = None,
    ) -> List[TerminologyMapping]:
        context_text = f"{section_title or ''} {text}".lower()
        lower_text = text.lower()
        mappings: List[TerminologyMapping] = []
        seen_pairs: set[Tuple[str, str]] = set()

        # 1. Exact & synonym matching in fragment text
        for concept in self.taxonomy.concepts:
            terms_to_check = [concept.canonical_term] + concept.synonyms
            for term in terms_to_check:
                pattern = re.compile(rf"\b{re.escape(term.lower())}\b")
                m = pattern.search(lower_text)
                if not m:
                    continue
                matched_str = text[m.start() : m.end()]
                pair = (matched_str.lower(), concept.concept_id)
                if pair in seen_pairs:
                    continue
                seen_pairs.add(pair)

                is_exact = term.lower() == concept.canonical_term.lower()
                ctx_ok, ctx_reason = self._validate_context(concept, context_text)
                base_conf = 0.95 if is_exact else 0.88
                conf = round(base_conf if ctx_ok else base_conf * 0.5, 3)

                status = self._determine_status(conf, ctx_ok)
                mappings.append(
                    TerminologyMapping(
                        original_term=matched_str,
                        suggested_canonical_term=concept.canonical_term,
                        taxonomy_concept_id=concept.concept_id,
                        match_type="exact" if is_exact else "synonym",
                        lexical_similarity=1.0,
                        embedding_similarity=(
                            round(self.embedding_provider.similarity(matched_str, concept.definition), 3)
                            if self.embedding_provider
                            else None
                        ),
                        contextual_validation_passed=ctx_ok,
                        contextual_validation_reason=ctx_reason,
                        mapping_confidence=conf,
                        mapping_status=status,
                    )
                )

        # 2. Lexical / embedding candidate matching for multi-word noun phrases not already matched
        for phrase in candidate_terms or []:
            p_low = phrase.strip().lower()
            content_words = [w for w in p_low.split() if w not in {"a", "an", "the", "of", "in", "on", "to", "for"}]
            if len(p_low) < 5 or len(content_words) < 2:
                continue
            if any(p_low == orig for orig, _ in seen_pairs):
                continue

            best_concept: Optional[TaxonomyConcept] = None
            best_lex = 0.0
            best_emb: Optional[float] = None
            best_score = 0.0

            for concept in self.taxonomy.concepts:
                ref_strings = [concept.canonical_term] + concept.synonyms
                lex_sim = self._lexical_similarity(p_low, ref_strings)
                emb_sim = (
                    self.embedding_provider.similarity(p_low, f"{concept.canonical_term}: {concept.definition}")
                    if self.embedding_provider
                    else None
                )
                combined = 0.5 * lex_sim + 0.5 * emb_sim if emb_sim is not None else lex_sim
                if combined > best_score:
                    best_score = combined
                    best_concept = concept
                    best_lex = lex_sim
                    best_emb = emb_sim

            if best_concept and best_score >= self.review_threshold:
                pair = (p_low, best_concept.concept_id)
                if pair in seen_pairs:
                    continue
                seen_pairs.add(pair)
                ctx_ok, ctx_reason = self._validate_context(best_concept, context_text)
                conf = round(best_score if ctx_ok else best_score * 0.55, 3)
                mappings.append(
                    TerminologyMapping(
                        original_term=phrase.strip(),
                        suggested_canonical_term=best_concept.canonical_term,
                        taxonomy_concept_id=best_concept.concept_id,
                        match_type="embedding" if (best_emb is not None and best_emb > best_lex) else "lexical",
                        lexical_similarity=round(best_lex, 3),
                        embedding_similarity=round(best_emb, 3) if best_emb is not None else None,
                        contextual_validation_passed=ctx_ok,
                        contextual_validation_reason=ctx_reason,
                        mapping_confidence=conf,
                        mapping_status=self._determine_status(conf, ctx_ok),
                    )
                )

        return mappings

    @staticmethod
    def _validate_context(concept: TaxonomyConcept, context_text: str) -> Tuple[bool, str]:
        for bad in concept.excluded_context_keywords:
            if bad in context_text:
                return False, f"Excluded context keyword '{bad}' detected for {concept.canonical_term}."
        if concept.context_keywords:
            hits = [kw for kw in concept.context_keywords if kw in context_text]
            if hits:
                return True, f"Validated by context keywords: {', '.join(hits[:3])}."
            return False, f"No supporting context keywords found for {concept.canonical_term}."
        return True, "No context restrictions violated."

    def _determine_status(self, conf: float, ctx_ok: bool) -> MappingStatus:
        if not ctx_ok:
            return MappingStatus.PENDING_REVIEW
        if conf >= self.accept_threshold:
            return MappingStatus.ACCEPTED
        if conf >= self.review_threshold:
            return MappingStatus.PENDING_REVIEW
        return MappingStatus.REJECTED

    @staticmethod
    def _lexical_similarity(phrase: str, targets: List[str]) -> float:
        try:
            vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4))
            mat = vec.fit_transform([phrase] + [t.lower() for t in targets])
            sims = cosine_similarity(mat[0:1], mat[1:])[0]
            return float(max(sims)) if len(sims) else 0.0
        except Exception:
            return 0.0

    @staticmethod
    def review_mapping(mapping: TerminologyMapping, accept: bool) -> TerminologyMapping:
        mapping.mapping_status = MappingStatus.ACCEPTED if accept else MappingStatus.REJECTED
        return mapping
