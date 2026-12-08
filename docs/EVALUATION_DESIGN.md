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
   - `GovernanceController`: Enforces read-only SQL allowlists, step/token budgets, prompt-hash caching with offline replay, and append-only audit logs.
   - `SQLEvidenceAgent`: Validates read-only SQL (rejects DDL/DML/PRAGMA/multi-statement, enforces `LIMIT`, enforces `bank_core.db`/`bank_archive.db` allowlists) and runs deterministic query contracts.
   - `DocumentEvidenceAgent`: Hybrid retrieval + verbatim quote grounding against source chunks.
   - `EvidenceCritic`: Injection scan + verbatim grounding check before any atom enters evaluation.
   - `EvidenceOrchestrator`: Runs `M1` (deterministic baseline) or `M4` (governed agentic loop with counterfactual flip-set evidence seeking).
7. **Deterministic Evaluator & Proof Explainer (`src/evaluation/evaluator.py`, `src/evaluation/explain.py`, `src/evaluation/sensitivity.py`)**:
   - Strong Kleene three-valued logic (`TRUE`, `FALSE`, `UNKNOWN`) + exception defeater checks + conflict detection (`INCONCLUSIVE` on contradictory required atoms).
   - Computes minimal proof core, counterfactual flip set, and programmatic sufficiency/necessity faithfulness checks.
   - Analyzes extraction sensitivity (`ExtractionSensitivityAnalyzer`) when Stage 1 fragments are flagged for review or unresolved.
