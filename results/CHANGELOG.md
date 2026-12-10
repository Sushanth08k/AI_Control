# Iteration Changelog (DEV Only)

## Round 1 -> Round 2
- **M-A (`bench/metrics.py`)**: Added suffix stemming in `_tokens()` so inflected verbs (`remediated` vs `remediate`) match under soft match.
- **M-A / M-E (`bench/run_dev_round.py`)**: Filtered superseded/draft/archived documents (`_filter_active_reqs`) before evaluating active extraction F1 and confidence calibration.
- **M-B (`bench/stage1_eval.py`)**: Evaluated `S0` fragment linking via `res.fragment_relationships` and `provenance_fragments` + compatibility guard, instead of raw substring slicing.
- **M-D (`bench/doc_gen/generator.py`)**: Added explicit section cross-reference (`Section 1.1`) in Section 3 and aligned `DUPLICATES` gold dependency between active and legacy requirements.
- **M-F (`bench/harness.py`, `bench/generator.py`)**: Added `exception_id`, `exception_reason`, `compensating_control` columns to `db_vulnerabilities`, overrode `BenchmarkSchemaBinder.resolve()` for `ENT-*` benchmark IDs, and set `exhaustively_scanned=True` on complete-coverage `SourceCoverage`.

## Round 2 -> Round 3
- **M-B / M-D (`bench/stage1_eval.py`)**: Fixed `_align_req_ids` to respect `document_names`/superseded status so `DUPLICATES` edges between active and legacy docs map to `(R5, R1)` instead of self-loops, fixed `S0` section cross-reference link resolution (`Section 1.1`), and fixed `B2` proximity to attach Section 3 fragments to the nearest preceding Section 2 anchor (`R2`).
