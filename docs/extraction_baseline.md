# Requirement extraction baseline

Development cases with provisional, assistant-authored labels. No independent human adjudication.
These results measure this fixture set only. A match identifies a source anchor. Complete means every annotated field, source phrase and cell passed for that anchor.

| Policy | Expected | Produced | Matched | Complete |
|---|---:|---:|---:|---:|
| orion | 4 | 5 | 4 | 2 |
| settlements | 3 | 4 | 3 | 2 |
| equipment | 3 | 3 | 3 | 3 |
| shipping | 5 | 5 | 5 | 5 |
| observations | 0 | 2 | 0 | 0 |

- Anchor precision 15/19 (78.9%)
- Anchor recall 15/15 (100.0%)
- Anchor F1 30/34 (88.2%)
- Complete on annotated checks 12/15 (80.0%)
- Required source phrases recovered 20/22 (90.9%)
- Required table cells located 6/6 (100.0%)

## Exact field checks

| Field | Correct / annotated |
|---|---:|
| action_lemma | 15/15 (100.0%) |
| actor | 15/15 (100.0%) |
| condition | 6/7 (85.7%) |
| dependency | 1/1 (100.0%) |
| exception | 0/1 (0.0%) |
| modality | 15/15 (100.0%) |
| normalized_deadline | 3/3 (100.0%) |
| normalized_frequency | 5/5 (100.0%) |
| normalized_retention_period | 2/2 (100.0%) |
| object | 14/15 (93.3%) |
| retention_period | 0/1 (0.0%) |

## Review queue

### orion

- Extra REQ-003 / Exception EXC-01 (Active Investigation Freeze): Any transaction associated with an open compliance inquiry or flagged with an active investigation status (investigation_status = 'ACTIVE') is strictly exempt from archival and source deletion.
- O2 / REQ-002 / exception expected Any transaction associated with an open compliance inquiry or flagged with an active investigation status (investigation_status = 'ACTIVE'), got [empty]
- O2 / REQ-002 / missing source / is strictly exempt from archival and source deletion
- O3 / REQ-004 / object expected Any account or record, got account or record
- O3 / REQ-004 / condition expected marked under legal hold (legal_hold = 1), got until investigation resolution; marked under legal hold (legal_hold = 1)
- O3 / REQ-004 / retention_period expected indefinitely until investigation resolution, got indefinitely

### settlements

- S1 has 2 candidate outputs (possible split or duplicate)
- Extra REQ-001 / Settlement officers must review unmatched payments.
- S1 / REQ-004 / missing source / These reviews must occur every week

### observations

- Extra REQ-001 / Retain March for 24 minutes duration.
- Extra REQ-002 / Retain April for 18 minutes duration.

Reproduce with `python -m bench.extraction_baseline`. See [scoring notes](../datasets/dev/extraction_baseline/README.md).
