# Related Work Positioning

## Deterministic vs. Agentic Compliance Checking
- Pure LLM-as-judge compliance pipelines suffer from non-reproducibility, ungrounded verdict flips, and conflation of polite acknowledgements with formal approvals.
- Pure rule-based compliance checkers (`M0`) fail on unstructured evidence (emails, disposition memos) and collapse missing evidence into `FAIL` (`M3`).

## Our Positioning
1. **Three-Valued Strong Kleene Adjudication + Coverage**: Distinguishes `FAIL` (complete-coverage violation) from `INCONCLUSIVE` (partial/unknown coverage or ungrounded/conflicting evidence).
2. **Multi-Aspect Evidence Sufficiency**: Models `DATA`, `LOG`, `PROOF`, `PROCEDURE`, and `ATTESTATION` separately so structured DB state alone cannot falsely pass a control that requires `PROOF` (e.g., CISO exception approval).
3. **Speech-Act Grounding**: Separates `APPROVAL` from `ACKNOWLEDGEMENT` and `CONDITIONAL_CONSENT` after stripping quoted email reply chains.
4. **Governed Multi-Agent Gathering (`M4`)**: Agents gather and type evidence behind read-only SQL guardrails, verbatim quote critics, prompt-hash caches, and append-only audit logs, while a deterministic adjudicator owns the verdict and produces faithful minimal proof cores and counterfactual flip sets.
