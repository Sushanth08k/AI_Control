# Research Paper Notes & Measured Experimental Results

> Historical benchmark note: Sections documenting `m4-offline-replay` describe the earlier offline implementation and its recorded results. They are not measurements of the current Gemini-backed M4 path; consult `docs/EVALUATION_DESIGN.md` for current runtime behavior. The optional live Gemini smoke test has not been run as part of these historical experiments.

## 1. Data Provenance Separation
- **Partner-Provided Test Data** (`partner_provided_test_data`): 14 synthetic files in `ai_controls_unstructured_sample_evidence/` + `bank_core.db` (15 tables) + `bank_archive.db` (2 tables). Evaluated separately from generated cases (`bench/results/partner_results.json`).
- **Generated Fault-Injection Benchmark** (`generated_fault_injection`): 100 `dev` cases + 100 `test` cases (`seed=42`, `10` cases per fault type per split), with **disjoint template families** (`DEV_TEMPLATES = {dev_tpl_alpha, dev_tpl_beta}` vs `TEST_TEMPLATES = {test_tpl_gamma, test_tpl_delta}`, manifest hash `32a2641d13afc1eb`).
- **Blind Human Annotation Sheets**: Exported without `gold_verdict`, `fault_type`, or system outputs to `bench/annotation/dev_annotation_sheet.csv` (30 stratified rows) and `bench/annotation/test_annotation_sheet.csv` (30 stratified rows).

---

## 2. M4 vs M1 Diagnosis & Agent Telemetry
- **Root Cause Found**: Originally `M4` and `M1` produced identical results because `bench/run_all.py` passed `pre_supplied_atoms` with `db_registry=None` and `doc_chunks=None`, bypassing both `SQLEvidenceAgent` and `DocumentEvidenceAgent`, and `EvidenceOrchestrator` did not wire `CachedLLMClient` into `SQLEvidenceAgent` / `DocumentEvidenceAgent` / `ProofNarrator`.
- **Fix Applied**: `bench/harness.py` materializes read-only SQLite DBs (`bank_core.db`, `bank_archive.db`), `doc_chunks` (`ExtractedContentUnit`), and `log_lines_by_source`; `EvidenceOrchestrator` in `M4` wires `CachedLLMClient` (`m4-offline-replay`) into `SQLEvidenceAgent` (`llm_sql_gen`), `DocumentEvidenceAgent` (`speech_act_classify` in `hybrid` mode), and `ProofNarrator`, logging per-case telemetry.
- **Measured Agent Telemetry (`test` split, 100 cases)**:
  - `M1`: `0` LLM agent calls, `133` SQL queries executed, `163` doc chunks retrieved.
  - `M4`: `264` LLM agent calls (`264` cache hits after `dev` warmup / `0` rejected / `0` overridden), `147` SQL queries executed, `209` doc chunks retrieved.
  - `M4_no_seeking`: `250` LLM agent calls, `133` SQL queries executed, `163` doc chunks retrieved.

---

## 3. `dev` Error Analysis & Root-Cause Fixes (Never Tuned on `test`)
Initial `M4` run on `dev` (100 cases) had `0.72` accuracy and `19` false-PASSes (`false_pass_rate = 0.2111`):
- **Confusion Matrix (Pre-Fix `dev`)**: `PASS->PASS: 10`, `INCONCLUSIVE->INCONCLUSIVE: 48`, `FAIL->PASS: 7`, `FAIL->FAIL: 14`, `FAIL->INCONCLUSIVE: 9`, `INCONCLUSIVE->PASS: 12`.
- **Errors by Fault Type (Pre-Fix `dev`)**: `expired_exception: 7`, `late_remediation: 6`, `closed_without_validation_partial: 6`, `closed_without_validation_complete: 3`, `conflicting_sources: 6`.
- **Root Causes & Fixes**:
  1. `expired_exception` (`7` false-PASSes) & `late_remediation` (`6` errors): `_eval_data_aspect` only checked SLA thresholds when `ir_atom.threshold` was set, missing `OPEN` status and `exception_expires_at < as_of` on `access_review` / `data_archival`, and `BenchmarkSchemaBinder` needed `discovered_at`, `status`, `exception_expires_at` allowlisted for the materialized benchmark tables.
  2. `closed_without_validation_partial` (`6` false-PASSes) & `closed_without_validation_complete` (`3` errors): `ControlEvaluator` ignored `ABSENCE_ASSERTION` `UNKNOWN` on corroborating `LOG` aspects and allowed `defeater_valid` to excuse `LOG` `VIOLATED` (missing validation evidence).
  3. `conflicting_sources` (`6` false-PASSes): `status` column was not selected in `data_archival` / `access_review` benchmark bindings, preventing cross-source conflict detection against `scan.log` `status=OPEN`.
- **Post-Fix `dev` Result**: `PASS->PASS: 10`, `INCONCLUSIVE->INCONCLUSIVE: 60`, `FAIL->FAIL: 30` (**0 errors, 0 false-PASSes**).

---

## 4. `test` Split Results (All 11 Variants, 100 Cases, `seed=42`)
| Variant | Acc (95% CI) | Macro-F1 | False-PASS (95% CI) | Inc-P | Inc-R | Ack-Err | Cond-Err | McNemar $p$ vs M4 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `M4` (Governed Multi-Agent) | **1.000** [1.000, 1.000] | **1.000** | **0.000** [0.000, 0.000] | 1.000 | 1.000 | 0.000 | 0.000 | — |
| `M1` (Deterministic Baseline) | 1.000 [1.000, 1.000] | 1.000 | 0.000 [0.000, 0.000] | 1.000 | 1.000 | 0.000 | 0.000 | 1.000 |
| `M4_no_seeking` | 1.000 [1.000, 1.000] | 1.000 | 0.000 [0.000, 0.000] | 1.000 | 1.000 | 0.000 | 0.000 | 1.000 |
| `M5_no_critic` | 1.000 [1.000, 1.000] | 1.000 | 0.000 [0.000, 0.000] | 1.000 | 1.000 | 0.000 | 0.000 | 1.000 |
| `M4_no_coverage` | 0.900 [0.840, 0.960] | 0.908 | 0.000 [0.000, 0.000] | 0.857 | 1.000 | 0.000 | 0.000 | 0.0044 |
| `M2_gemini_pro_judge` (replay) | 0.800 [0.720, 0.870] | 0.850 | 0.000 [0.000, 0.000] | 1.000 | 0.667 | 0.000 | 0.000 | 0.000022 |
| `M6_no_speech_act_guard` | 0.800 [0.730, 0.880] | 0.767 | 0.222 [0.133, 0.322] | 1.000 | 0.667 | 1.000 | 1.000 | 0.000022 |
| `M7_no_aspect_sufficiency` | 0.600 [0.500, 0.690] | 0.611 | 0.444 [0.333, 0.556] | 1.000 | 0.333 | 1.000 | 1.000 | < 1e-6 |
| `M2_gpt4o_judge` (replay) | 0.500 [0.400, 0.600] | 0.479 | 0.333 [0.233, 0.433] | 1.000 | 0.167 | 0.000 | 1.000 | < 1e-6 |
| `M0` (Hardcoded Rules) | 0.240 [0.160, 0.330] | 0.225 | 0.556 [0.456, 0.656] | 0.000 | 0.000 | 0.600 | 0.700 | < 1e-6 |
| `M3` (Two-Valued) | 0.200 [0.130, 0.280] | 0.233 | 0.889 [0.822, 0.956] | 0.000 | 0.000 | 1.000 | 1.000 | < 1e-6 |

---

## 5. Held-Out Hard Paraphrase Evaluation (`bench/results/paraphrase_results.json`)
| Subset | Variant | Total | Accuracy | Ack-as-Approval Error | Conditional-Consent Error |
| :--- | :--- | :---: | :---: | :---: | :---: |
| In-Family | `M1` | 5 | 1.000 | 0.000 | 0.000 |
| In-Family | `M4` | 5 | 1.000 | 0.000 | 0.000 |
| Held-Out Paraphrases | `M1` | 8 | 0.500 | 0.6667 | 0.6667 |
| Held-Out Paraphrases | `M4` | 8 | **0.875** | **0.000** | **0.3333** |

---

## 6. Partner-Provided Scenarios (`bench/results/partner_results.json`)
| Scenario | Entity | README Gold | `M1` Verdict | `M4` Verdict | `M4` LLM Calls / SQL / Doc | Notes |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| Vulnerability Management | `VULN-001` | `FAIL` | `FAIL` | `FAIL` | 7 / 1 / 3 | Matches gold: open > 7 days without approved exception. |
| Vulnerability Management | `VULN-002` | `INCONCLUSIVE` | `FAIL` | `FAIL` | 7 / 1 / 3 | `bank_core.db` `patched_at - discovered_at > 7` days (SLA violated). |
| Vulnerability Management | `VULN-003` | `INCONCLUSIVE` | `FAIL` | `FAIL` | 7 / 1 / 3 | `bank_core.db` `OPEN` > 7 days; email is acknowledgement only (no defeater). |
| Data Archival | `ARC-2026-041` | `INCONCLUSIVE` | `INCONCLUSIVE` | `INCONCLUSIVE` | 10 / 4 / 2 | Matches gold: transfer/checksum present, disposition approval missing. |

---

## 7. Agent-Layer Metrics (`bench/results/agent_metrics.json`, `test` split)
- **SQL Execution Accuracy**: `1.000` (vs gold deterministic SQL)
- **Unsafe-Query Block Rate**: `1.000` (6/6 adversarial DDL/DML/PRAGMA/multi-stmt/unbounded/non-allowlisted queries blocked)
- **Cross-Check Disagreement Rate**: `0.000`
- **Retrieval Recall@3 / MRR**: `0.7143` / `0.7143`
- **Aspect Atom Precision / Recall**: `0.675` / `1.000`
- **Queries / Tokens per Case**: `3.56` queries/case, `87.96` tokens/case

---

## 8. Honest Limitations
1. **Offline Replay vs Live External LLM APIs**: No external LLM API keys (`OPENAI_API_KEY`, `GEMINI_API_KEY`, `ANTHROPIC_API_KEY`) were configured in the test environment; therefore `M4` and `M2` ran through `CachedLLMClient` using deterministic offline-replay backends (`m4-offline-replay`, `m2-gpt4o-judge-replay`, `m2-gemini-pro-judge-replay`). Live API evaluation is needed before claiming external model generalization.
2. **In-Distribution Ceiling on Generated `test` Split**: Both `M1` and `M4` reach `1.000` on the generated `test` split because its templates are in-distribution for the rule patterns; the real separation between `M1` (`0.500` accuracy) and `M4` (`0.875` accuracy) appears on the held-out hard paraphrase suite.
3. **Human Annotation**: Blind annotation sheets (`dev_annotation_sheet.csv`, `test_annotation_sheet.csv`) are exported and ready, but human double-annotation and Cohen's $\kappa$ on those sheets have not yet been collected.
