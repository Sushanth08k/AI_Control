# Local semantic matching for policy extraction

The extraction pipeline can use the all-MiniLM-L6-v2 sentence encoder on the CPU. It compares passages locally. It does not call an LLM or send document text to a model service.

## Using the feature

Run a fresh extraction. The Streamlit caption displays **Local MiniLM + rules** or **Rules only**. Under **Requirement dependencies**, suggested links appear first. Expand one to inspect the condition, source and target passages, and cosine similarity. The score describes text similarity. It is not a probability that the policy permits an exception.

The optional packages are in [requirements-semantic.txt](../requirements-semantic.txt). The loader looks for the Chroma ONNX export at `~/.cache/chroma/onnx_models/all-MiniLM-L6-v2/onnx`. Set `CONTROL_MINILM_DIR` to another local folder containing the matching `model.onnx` and `tokenizer.json`. No weights are downloaded automatically. Missing packages or weights leave the rules available. Set `CONTROL_EMBEDDINGS=off` or use `ControlExtractionPipeline(use_embeddings=False)` for a rules-only run.

## How matching works

1. The fragment matcher checks document identity, scope and relationship type. For eligible supporting fragments, cosine similarity can raise the ranking bonus to at most 0.06. The lexical bonus remains available. The matching trace includes the score.
2. For conditional links, the dependency builder looks for explicit exclusions and short triggers such as “After remediation”. It checks source document IDs, shared scope terms and the named action among the alternatives. A provisional minimum cosine similarity of 0.50 filters proposals. These rules can miss paraphrases and longer conditions. The encoder reads at most 256 tokens per passage.
3. Each proposal stores both fragment IDs, both source passages, applicability, similarity and a review flag. The evaluation compiler skips these links. An exception to routine deletion cannot automatically waive destruction. Verification after remediation cannot automatically become a condition on mitigation. No approval workflow has been added.

## Finding supporting passages across sections

Under **Fragment relationships**, expand a suggested anchor to compare the original passages, section titles, proposed fields and warnings. In JSON, `SEMANTIC_RETRIEVAL` indicates a review suggestion and `SEMANTIC_SCHEDULE` indicates an applied frequency. Both carry the source references, rank and cosine similarity.

Only a named frequency in a schedule, calendar or frequencies section can be applied automatically. The anchor must be mandatory, have no other supporting association or existing qualification, and match the normalized action and object. One candidate must clear retrieval with a score of at least 0.55 and no competing schedule. The threshold is provisional. For example, the matcher treats vendor assessments and evaluation of third-party suppliers as equivalent. Applied frequencies change the requirement text and timing fields while preserving the original text and both citations. Deadlines and exceptions from this fallback remain review-only.

For example, “Vendor assessments take place quarterly” can qualify “Procurement officers must evaluate third-party suppliers” several sections away. Named schedule entries are kept separate from the nearest obligation. With embeddings disabled, they remain available for review.

The fallback searches eligible obligations in the same document for unresolved qualifiers and exceptions. It excludes table rows, explicit references, list items with a lead-in, and incompatible contexts. It does not recover text the parser discarded. For named schedules the query is the activity without its time expression. The matcher compares the activity with the sentence and a multi-word object. When only the object clears the minimum and scores below 0.40, the action and object together must also clear it.

The provisional minimum is 0.35. The UI shows up to three candidates. It flags scores below 0.50, gaps under 0.08 between the best two, and fields already stated by the anchor. These cutoffs were developed on a small synthetic sample. Re-run `python -m bench.semantic_retrieval` with the model installed to reproduce the [six checks](../output/semantic_retrieval/review.md). The [source labels](../datasets/dev/semantic_retrieval/checks.csv) include two entries where no anchor should be proposed.

## Duplicate obligations and conditional links

The reconstructor compares obligations within a document. It normalizes equivalent time units and a limited set of verbs, such as “keep” and “retain” when a retention period is present. For taxonomy substitutions it requires an accepted whole phrase with the same length and head noun. For example, “Information assets” can match “Data assets”, while “Data repositories” remains distinct. Similarity alone cannot merge obligations.

The comparison preserves actor, modality, qualifiers, deadlines, duration, approvals, evidence and residual wording. Different clause identifiers and separate table rows can keep otherwise similar duties separate. Merged obligations retain their source fragments and field citations. The first requirement supplies the displayed wording.

Named exemptions such as “inspection of generators” require the activity and object to match. Where two responsible actors remain possible, the exemption stays unresolved. A section citation alone does not establish a prerequisite.

Conditional proposals in the JSON include `applicable_action` and `applicable_requirement_id`. These identify which alternative is affected. A legal hold can restrict deletion without changing the destruction alternative. Verification after remediation concerns the remediation branch. The compiler continues to skip review-only proposals. [Action-level checks](../datasets/dev/relationships/action_scope.csv) verify the proposed scope separately from automated evaluation.

## Development results

Compare [the previous extraction](../output/banking_controls/pre_embeddings.json) with the [new extraction](../output/banking_controls/extraction.json) and [relationship review](../output/banking_controls/relationships.md). The ten PDFs produced 14 passing checks and five suggestions needing review. All five correspond to previously missed pairs. The document set informed implementation and threshold selection, so these are development observations. The contribution of embedding similarity alone has not been isolated from the new matching rules.

To regenerate the reports, run these commands from the project root in the project environment.

```powershell
python -m bench.banking_comparison --archive "path/to/the/original.zip"
python -m bench.relationship_review --refresh
```
