# Step 3: Control Evaluation & Explainability — Design

## Architecture Overview
Step 3 evaluates Stage 1 `ControlRequirement` and `RequirementDependency` outputs against structured databases (`SQLiteReadOnlyConnector`: `bank_core.db`, `bank_archive.db`) and unstructured evidence (`FileEvidenceConnector`: emails, logs, approvals, attestations) to return `PASS`, `FAIL`, `INCONCLUSIVE`, or `NON_EVALUABLE`.

The primary system (**M4**, governed multi-agent) separates **evidence gathering/typing** (agents + deterministic extractors) from **verdict adjudication** (deterministic Strong Kleene evaluator):
1. **Normalization (`src/evaluation/normalize.py`)**: Normalizes durations, frequencies, thresholds, per-tier retention maps, and `ModalityType.UNKNOWN` (`is_evaluable=False`).
2. **Multi-Aspect Planner (`src/evaluation/aspects.py`)**: Decomposes each requirement into typed evidence needs (`DATA`, `LOG`, `PROOF`, `PROCEDURE`, `ATTESTATION`) with explicit `required` vs `corroborating` sufficiency profiles.
3. **Requirement IR & Compiler (`src/evaluation/ir.py`, `src/evaluation/compiler.py`)**: Compiles requirements and Stage 1 dependencies into typed `IRAtom` predicates and `ExceptionDefeater` rules (approver role, approval date, expiry).
4. **Evidence & Speech-Act Layer (`src/evaluation/evidence.py`, `src/evaluation/speech_acts.py`)**: Extracts structured/log/document evidence atoms and classifies speech acts (`APPROVAL`, `ACKNOWLEDGEMENT`, `REQUEST`, `REJECTION`, `ATTESTATION`, `CONDITIONAL_CONSENT`) while stripping quoted email reply chains.
5. **Coverage & Schema Binding (`src/evaluation/coverage.py`, `src/evaluation/binder.py`)**: Tracks `SourceCoverage` (`complete`, `partial`, `unknown`) so missing rows in partial/unscanned sources yield `INCONCLUSIVE` rather than false `FAIL`.
6. **Governed Agents (`src/evaluation/agents/`)**:
   - `GeminiLLMClient`: Uses the official `google-genai` SDK, `GEMINI_API_KEY`, and `GEMINI_MODEL` (default `gemini-3.8-flash`) for schema-validated JSON operations with bounded retries, timeouts, context-bound cache, and usage counters.
   - `GovernanceController`: Enforces read-only SQL allowlists, step/token budgets, model-operation permissions, and append-only audit logs. Gemini cache stores validated structured responses outside the repository and keys entries by provider, model, schema, and exact request context.
   - `SQLEvidenceAgent`: Builds parameterized deterministic queries and validates read-only SQL (rejects DDL/DML/PRAGMA/multi-statement, enforces `LIMIT`, table/column allowlists, and entity query contracts). Gemini is not used to write or execute SQL; it may select only among validated schema-binding candidates when deterministic binding is ambiguous.
   - `DocumentEvidenceAgent`: Uses TF-IDF retrieval and exact entity/source checks, then Gemini structured interpretation in M4. Exact quotations are grounded against the source chunk; deterministic guards prevent a model approval from overriding request, acknowledgement, denial, conditional consent, or procedure-source restrictions.
   - Cross-source interpretation is a Gemini diagnostic only; it does not adjudicate conflicts or change evidence atoms or verdicts.
   - `EvidenceCritic`: Injection scan + verbatim grounding check before any atom enters evaluation.
   - `EvidenceOrchestrator`: Runs `M1` without external API clients, or `M4` with Gemini for the supported semantic tasks. Missing keys and failed/invalid model operations are recorded; model-derived evidence is omitted on failure, while deterministic SQL/log/date processing remains available. Reports distinguish configured and actually used providers, API calls, cache hits, retries, failures, tokens, and latency.
7. **Deterministic Evaluator & Proof Explainer (`src/evaluation/evaluator.py`, `src/evaluation/explain.py`, `src/evaluation/sensitivity.py`)**:
   - Strong Kleene three-valued logic (`TRUE`, `FALSE`, `UNKNOWN`) + exception defeater checks + conflict detection (`INCONCLUSIVE` on contradictory required atoms).
   - Computes minimal proof core, counterfactual flip set, and programmatic sufficiency/necessity faithfulness checks.
   - Analyzes extraction sensitivity (`ExtractionSensitivityAnalyzer`) when Stage 1 fragments are flagged for review or unresolved.

M4 is not considered to have used live Gemini unless a structured model response has passed validation. A cache-only result is reported separately from a successful API response. The optional live smoke test requires both `GEMINI_API_KEY` and explicit `GEMINI_LIVE_SMOKE=1`; mocked tests do not establish live connectivity.
