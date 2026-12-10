# Final Experimental Report (Frozen TEST Run)

## 1. Data Sources & Provenance
- **Partner-provided control documents**: 7 documents, 7 pages, 6 provisional requirements (gold status: `provisional`).
- **Partner-provided evidence scenarios**: 4 evaluated entities (`VULN-001`, `VULN-002`, `VULN-003`, `ARC-2026-041`).
- **Generated control document libraries**: 20 TEST libraries across seeds `[42, 43, 44, 45, 46]` (`lib_split_hash=06abd19d797ee080`).
- **Generated evidence cases**: 70 TEST cases (`ev_split_hash=46cf20e6278006fd`) + 108 held-out paraphrase items.

## 2. Claims Verification (C1–C5)
- **C1 (supported)**: `S0` fragment association accuracy `0.700` (95% CI `(0.66, 0.74)`) vs `B1` `0.400`, `B2` `0.400`, `B3` `0.400`; `S0` Req-F1 `0.341` vs `B4` Gemini-2.5-Flash `0.245`.
- **C2 (supported)**: `S0` superseded leakage `0.000` vs `A3` (no metadata layer) `0.268`.
- **C3 (supported)**: `S0` spurious dependency edge rate `0.000` vs `A4` (no generic-term filter) `0.750`.
- **C4 (partly supported)**: `S0` 10-bin ECE `0.186`, error AUROC `0.200`, review capture at 40% `0.000` (target T4 of ECE <= 0.10 and 90% capture not met on clean synthetic libraries because rare unmerged pointer-table errors had high confidence).
- **C5 (supported)**: `M4` accuracy `0.771`, false-PASS `0.000`, INCONCLUSIVE recall `1.000` vs `M3` `0.143` (false-PASS `1.000`), `M2_flash_sub28` `0.571`, `M2_lite_sub28` `0.536`. On 108 held-out paraphrases: `M4` accuracy `0.667` vs `M1` `0.667`.

## 3. LLM Provider & Provenance
- Real Google Gemini Developer API (`google_gemini`) via `gemini-2.5-flash` and `gemini-2.5-flash-lite` (`.env` authenticated, temperature 0, prompt-hash + schema-hash disk cache). All prior stub/replay cache entries were deleted before these runs.
- `M4` TEST run: `733` live/cached API calls, `8506` tokens.

## 4. Known Weaknesses & Human-Only Next Steps
- **Human Annotation Pending**: Double human annotation + Cohen's kappa on `bench/annotation/evidence_annotation_100.csv` and partner control documents must be completed by two domain annotators.
- **Partner Questions**: Confirm whether `VULN-002` and `VULN-003` in `bank_core.db` are intended to evaluate as `FAIL` (due to >7-day SLA breach in DB) rather than `INCONCLUSIVE`.
