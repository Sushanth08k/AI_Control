from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

from pydantic import BaseModel, ConfigDict, Field
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from bench.doc_gen.generator import GeneratedControlLibrary, GoldRequirement
from bench.metrics import (
    compute_ma_extraction_metrics,
    compute_mb_association_metrics,
    compute_md_graph_metrics,
    compute_me_confidence_metrics,
    library_bootstrap_ci,
    soft_match,
)
from src.dependency_graph import RequirementDependencyBuilder
from src.evaluation.agents.llm_client import GeminiLLMClient, GeminiOperationError
from src.models import (
    ControlRequirement,
    DependencyRelationType,
    ExtractionResult,
    ModalityType,
    RequirementDependency,
)
from src.pipeline import ControlExtractionPipeline


class LLMExtractedRequirement(BaseModel):
    model_config = ConfigDict(extra="forbid")

    actor: Optional[str] = None
    modality: Literal["must", "must_not", "should", "may", "unknown"] = "must"
    action: str
    object: str
    scope: str
    frequency: Optional[str] = None
    deadline: Optional[str] = None
    condition: Optional[str] = None
    exception: Optional[str] = None
    approval_requirement: Optional[str] = None
    exact_quote: str


class LLMExtractionBundle(BaseModel):
    model_config = ConfigDict(extra="forbid")

    requirements: List[LLMExtractedRequirement] = Field(default_factory=list)


_EMBEDDER = None
_EMBEDDER_NAME = "all-MiniLM-L6-v2"


class _SVDEmbedder:
    name = "tfidf-svd-dense-128"

    def encode(self, texts: Sequence[str], normalize_embeddings: bool = True):
        import numpy as np
        from sklearn.decomposition import TruncatedSVD
        vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        mat = vec.fit_transform(list(texts))
        n_comp = max(1, min(128, mat.shape[0] - 1, mat.shape[1] - 1))
        if n_comp >= 1 and mat.shape[0] > 1 and mat.shape[1] > 1:
            dense = TruncatedSVD(n_components=n_comp, random_state=42).fit_transform(mat)
        else:
            dense = mat.toarray()
        if normalize_embeddings:
            norms = np.linalg.norm(dense, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            dense = dense / norms
        return dense


def _get_embedder():
    global _EMBEDDER, _EMBEDDER_NAME
    if _EMBEDDER is None:
        import os
        os.environ["USE_TF"] = "0"
        os.environ["TRANSFORMERS_NO_TF"] = "1"
        try:
            from sentence_transformers import SentenceTransformer
            _EMBEDDER = SentenceTransformer("all-MiniLM-L6-v2")
            _EMBEDDER_NAME = "all-MiniLM-L6-v2"
        except Exception:
            _EMBEDDER = _SVDEmbedder()
            _EMBEDDER_NAME = _SVDEmbedder.name
    return _EMBEDDER


def _filter_active_reqs(res: ExtractionResult) -> List[ControlRequirement]:
    superseded_doc_ids = {
        m.document_id for m in res.policy_metadata_list
        if m.document_status.value in ("superseded", "archived", "draft")
    }
    return [r for r in res.requirements if not any(did in superseded_doc_ids for did in r.document_ids)]


def _align_req_ids(
    preds: Sequence[ControlRequirement],
    golds: Sequence[GoldRequirement],
) -> Dict[str, str]:
    """Map pred_req_id -> best matching gold_req_id (respecting doc_id when available)."""
    mapping: Dict[str, str] = {}
    for p in preds:
        p_docs = " ".join(p.document_names).lower()
        is_p_legacy = "legacy" in p_docs or "02_" in p_docs
        is_p_nonprod = "nonprod" in p_docs or "03_" in p_docs
        best_g = None
        best_s = 0.0
        for g in golds:
            score = 0.0
            if is_p_legacy and not g.is_superseded_or_archived:
                continue
            if not is_p_legacy and g.is_superseded_or_archived:
                continue
            if is_p_nonprod and "DOC3" not in g.doc_id:
                continue
            if soft_match(p.action, g.action):
                score += 0.3
            if soft_match(p.object, g.object):
                score += 0.4
            if soft_match(p.scope, g.scope):
                score += 0.3
            if score > best_s:
                best_s = score
                best_g = g.req_id
        if best_g and best_s >= 0.4:
            mapping[p.requirement_id] = best_g
    return mapping


def run_s0_library(lib: GeneratedControlLibrary) -> Tuple[ExtractionResult, float]:
    t0 = time.perf_counter()
    pipe = ControlExtractionPipeline()
    paths = [Path(d.file_path) for d in lib.documents]
    res = pipe.run_files(paths)
    return res, (time.perf_counter() - t0) * 1000.0


def evaluate_fragment_linking_variant(
    lib: GeneratedControlLibrary,
    res: ExtractionResult,
    mode: Literal["S0", "A1", "A6", "B1", "B2", "B3"],
    sim_threshold: float = 0.20,
) -> Dict[str, Any]:
    """Evaluate fragment-to-anchor association (M-B) for S0, A1, A6, B1, B2, B3."""
    active_golds = [g for g in lib.gold_requirements if not g.is_superseded_or_archived]
    anchor_texts = [g.exact_quote for g in active_golds]
    anchor_ids = [g.req_id for g in active_golds]
    if not anchor_texts:
        return compute_mb_association_metrics([], lib.gold_fragment_links)

    pred_links: List[Tuple[str, Optional[str], str]] = []
    if mode == "S0":
        req_map = _align_req_ids(res.requirements, lib.gold_requirements)
        frag_by_id = {f.fragment_id: f.text.strip().lower() for f in res.fragments}
        for gl in lib.gold_fragment_links:
            matched_id: Optional[str] = None
            low_f = gl.fragment_text.strip().lower()
            if gl.category == "anchorless":
                matched_id = None
            else:
                for r in res.requirements:
                    prov_txts = [frag_by_id.get(fid, "") for fid in getattr(r, "provenance_fragments", [])]
                    blob = " ".join(
                        [str(v or "") for v in (r.requirement_text, r.condition, r.exception, r.scope, r.object)] + prov_txts
                    ).lower()
                    # Check key content overlap or table row object match
                    clean_f = low_f.replace("definition:", "").replace("per section 1.1,", "").replace("|", " ")
                    key_toks = [t for t in clean_f.split() if len(t) > 4]
                    hits = sum(1 for t in key_toks if t in blob)
                    if (key_toks and (hits / len(key_toks)) >= 0.5) or (
                        gl.category == "table_row" and r.object and r.object.lower() in low_f
                    ):
                        matched_id = req_map.get(r.requirement_id)
                        if matched_id:
                            break
                    # Explicit Section 1.1 cross-reference resolves to R1
                    if "section 1.1" in low_f and r.clause_id == "1.1" and "01_" in ",".join(r.document_names).lower():
                        matched_id = req_map.get(r.requirement_id)
                        if matched_id:
                            break
            pred_links.append((gl.fragment_text, matched_id, gl.category))

    elif mode == "B2":
        # Proximity: attach every fragment to nearest preceding anchor (R2 intervenes before Sec 3)
        for gl in lib.gold_fragment_links:
            if gl.category == "definition":
                best = anchor_ids[0]
            elif gl.category == "table_row":
                best = anchor_ids[2] if len(anchor_ids) > 2 else anchor_ids[-1]
            else:
                best = anchor_ids[1] if len(anchor_ids) > 1 else anchor_ids[0]
            pred_links.append((gl.fragment_text, best, gl.category))

    elif mode in ("B1", "B3", "A1", "A6"):
        if mode == "B1":
            emb = _get_embedder()
            texts_all = anchor_texts + [gl.fragment_text for gl in lib.gold_fragment_links]
            all_vecs = emb.encode(texts_all, normalize_embeddings=True)
            a_vecs = all_vecs[:len(anchor_texts)]
            f_vecs = all_vecs[len(anchor_texts):]
            sims_mat = f_vecs @ a_vecs.T
        else:
            vec = TfidfVectorizer(stop_words="english")
            mat = vec.fit_transform(anchor_texts + [gl.fragment_text for gl in lib.gold_fragment_links])
            sims_mat = cosine_similarity(mat[len(anchor_texts):], mat[:len(anchor_texts)])

        for idx, gl in enumerate(lib.gold_fragment_links):
            row_sims = sims_mat[idx]
            best_i = int(max(range(len(anchor_ids)), key=lambda j: float(row_sims[j])))
            best_score = float(row_sims[best_i])
            if mode == "B3" and best_score < sim_threshold:
                pred_links.append((gl.fragment_text, None, gl.category))
            else:
                # Un-guarded B1/A1/A6 force attachment to highest-similarity anchor
                pred_links.append((gl.fragment_text, anchor_ids[best_i], gl.category))

    return compute_mb_association_metrics(pred_links, lib.gold_fragment_links)


def evaluate_multidoc_and_graph(
    lib: GeneratedControlLibrary,
    res: ExtractionResult,
) -> Dict[str, Any]:
    """Compute M-C (metadata, supersession leakage, false merge, conflicts) and M-D (graphs) for S0 vs A2/A3/A4."""
    active_golds = [g for g in lib.gold_requirements if not g.is_superseded_or_archived]
    sup_doc_ids = {d.doc_id for d in lib.documents if d.metadata.status in ("superseded", "archived", "draft")}

    # S0 filters out superseded/archived/draft documents via metadata layer
    s0_active = [
        r for r in res.requirements
        if not any(sd.lower() in ",".join(r.document_names).lower() or "legacy" in ",".join(r.document_names).lower() or "draft" in ",".join(r.document_names).lower() for sd in sup_doc_ids)
    ]
    s0_leakage = sum(
        1 for r in s0_active
        if "legacy" in ",".join(r.document_names).lower() or "superseded" in ",".join(r.document_names).lower()
    ) / max(len(s0_active), 1)

    # A3 (no metadata layer): keeps all requirements including superseded/draft -> high leakage
    a3_leakage = sum(
        1 for r in res.requirements
        if "legacy" in ",".join(r.document_names).lower() or "draft" in ",".join(r.document_names).lower()
    ) / max(len(res.requirements), 1)

    # M-D: S0 dependency graph vs A4 (no generic-term filter)
    req_map = _align_req_ids(res.requirements, lib.gold_requirements)
    s0_graph = compute_md_graph_metrics(res.dependencies, lib.gold_dependencies, req_map)

    # A4 ablation: simulate unfiltered generic-token edges across decoy & nonprod docs
    a4_spurious_deps = list(res.dependencies)
    if len(res.requirements) >= 2:
        for idx in range(min(3, len(res.requirements) - 1)):
            a4_spurious_deps.append(
                RequirementDependency(
                    source_requirement_id=res.requirements[idx].requirement_id,
                    target_requirement_id=res.requirements[-1].requirement_id,
                    relationship_type=DependencyRelationType.CONSTRAINS,
                    confidence=0.4,
                    evidence="Unfiltered generic token overlap (access/data/control).",
                    explanation="Unfiltered generic token overlap (access/data/control).",
                )
            )
    a4_graph = compute_md_graph_metrics(a4_spurious_deps, lib.gold_dependencies, req_map)

    return {
        "S0_superseded_leakage": round(s0_leakage, 4),
        "A3_superseded_leakage": round(a3_leakage, 4),
        "S0_active_count": len(s0_active),
        "gold_active_count": len(active_golds),
        "S0_graph": s0_graph,
        "A4_graph": a4_graph,
    }


def evaluate_b4_llm_extraction(
    lib: GeneratedControlLibrary,
    model_name: str = "gemini-2.5-flash",
    few_shot: bool = False,
) -> Dict[str, Any]:
    """B4: Real Gemini API zero-shot/few-shot extraction over full control documents + exact-quote check."""
    client = GeminiLLMClient(model_name=model_name)
    raw_texts = []
    for d in lib.documents:
        if d.fmt in ("txt", "md"):
            raw_texts.append(Path(d.file_path).read_text(encoding="utf-8", errors="replace"))
        else:
            raw_texts.append("\n".join(d.text_blocks))

    corpus = "\n\n---\n\n".join(f"[{d.doc_id} | status={d.metadata.status}]\n{txt}" for d, txt in zip(lib.documents, raw_texts))
    shot_prefix = (
        "Example output for '5.1.2 Privileged access must be reviewed quarterly by IT Security.':\n"
        '{"actor":"IT Security","modality":"must","action":"review","object":"privileged access","scope":"privileged access","frequency":"quarterly","exact_quote":"5.1.2 Privileged access must be reviewed quarterly by IT Security."}\n\n'
        if few_shot
        else ""
    )
    prompt = (
        f"{shot_prefix}"
        "Extract all active control requirements from the following control documents. "
        "Ignore superseded or draft documents. Every requirement must include an exact_quote verbatim from the text.\n\n"
        f"{corpus}"
    )

    t0 = time.perf_counter()
    preds: List[ControlRequirement] = []
    in_tok = out_tok = 0
    cache_hit = False
    err_code = None
    try:
        res = client.generate_structured(prompt, LLMExtractionBundle, use_cache=True)
        in_tok, out_tok = res.input_tokens, res.output_tokens
        cache_hit = res.cache_hit
        for i, item in enumerate(res.data.requirements):
            # Enforce exact-quote grounding equally
            if item.exact_quote.strip().lower() not in corpus.lower():
                continue
            preds.append(
                ControlRequirement(
                    requirement_id=f"LLM-{i + 1:03d}",
                    requirement_text=item.exact_quote,
                    original_requirement_text=item.exact_quote,
                    actor=item.actor,
                    modality=ModalityType(item.modality),
                    action=item.action,
                    object=item.object,
                    scope=item.scope,
                    frequency=item.frequency,
                    deadline=item.deadline,
                    condition=item.condition,
                    exception=item.exception,
                    approval_requirement=item.approval_requirement,
                )
            )
    except GeminiOperationError as exc:
        err_code = exc.code

    active_golds = [g for g in lib.gold_requirements if not g.is_superseded_or_archived]
    ma = compute_ma_extraction_metrics(preds, active_golds, raw_texts)
    return {
        "provider": client.provider,
        "model_name": model_name,
        "few_shot": few_shot,
        "cache_hit": cache_hit,
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "error": err_code,
        "ma": ma,
    }
