# Extraction development baseline

Run `python -m bench.extraction_baseline` from the repository root. It reads the five files referenced in [the manifest](manifest.json), runs each through the local extraction pipeline and rewrites [the report](../../../docs/extraction_baseline.md). The manifest uses the existing external evaluation format. The strict scorer has different matching rules from the general CLI evaluator, so compare results from the same scorer.

## Label decisions made before scoring

These are provisional development labels. The ORION policy is the existing project fixture. The other four examples and all expected answers were authored by the assistant. They are available for debugging and must stay out of final test results.

- ORION has four primary duties under this counting convention. EXC-01 restricts both archival and deletion. A standalone exemption is counted as extra here, even though storing it separately with two explicit links could also be valid. For deletion we require the exemption source link. For archival we additionally check the exception field. EXC-02 establishes its own preservation duty.
- Settlements describes one recurring review twice. Both sentences and the timing continuation should support one duty. The history of the portal adds no duty.
- Equipment has three schedule rows. The introductory statement establishes mandatory status. Check both the row number and column header for each frequency and condition. No actor is stated.
- Shipping includes two reporting obligations with different actors and time units. A recommendation and a prohibition each count as one duty.
- Observations contains only past results. No requirement is expected.

## Reading the scores

Each case has one UTF-8 text or Markdown file. Match a literal anchor phrase against original or reconstructed wording from the same file. NetworkX finds a maximum-cardinality one-to-one assignment, preferring original wording, then rendered wording, then later outputs on ties. Multiple candidates are flagged for inspection. This is a diagnostic for possible splits and merges, not an adjudicated split or merge rate.

Precision divides matched anchors by outputs. Recall divides matched anchors by expected obligations. F1 is their harmonic mean. Field scores include missed duties. Empty expected actor means no actor should be assigned. Unlisted fields are unscored. Exact field equality ignores case, repeated whitespace and trailing periods. A formatting or field-boundary difference can fail despite the text retaining the meaning.

Source coverage checks that each required phrase occurs in a cited fragment from the same file. Cell coverage checks the annotated provenance fields. Extra source links, unlisted fields and paraphrases are not fully evaluated. A complete match passes all listed checks for the selected candidate. Extras separately reduce precision.

## Before reporting general accuracy

Use unseen, appropriately authorized documents in a separate test split. Give two reviewers only the documents and annotation instructions. Record both label sets, resolve disagreements about obligation boundaries and source spans, then freeze the adjudicated answers before running extraction. Include tables, cross-section exceptions, near-duplicates and evidence-only reports. Report counts with every percentage, especially for rare fields.
