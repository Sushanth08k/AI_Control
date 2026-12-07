# Requirement reconstruction redesign (Stage B + Stage D)

## Why the old extraction was wrong
* **Stage B** matched ~20 independent regexes against the *whole sentence*. Actor, action, condition, deadline and
  dependency were all picked from the same string, so one phrase could populate several fields ("before ..." was both
  deadline and dependency), actors came from a fixed vocabulary, and without spaCy's parser `action` became the
  whole sentence.
* **Stage D** joined fragments by TF-IDF similarity of short sentences plus fixture-specific special cases
  (e.g. a hard-coded "the results must be retained" rule). The context graph was built but never consulted.
* The dependency graph turned *any* requirement carrying an exception into an "exception rule" for every other one.

## New design (no LLM, no statistical parser)
| Module | Role |
|---|---|
| `src/linguistics.py` | lemmatiser, verb-class lexicon, number/duration grammar, role detection, sentence splitter that understands `5.1.2` |
| `src/clause_parser.py` | 4-pass grammar: carve adjuncts (exception, condition, deadline, frequency, retention, approval, ordering, purpose, references) -> deontic split -> voice/verb segments -> actor/object roles. Passive agent = actor; coordinated verbs and conjoined subjects become atomic fragments |
| `src/fragment_extractor.py` | fragments from sentences, list items (lead-in expansion), table rows (header semantics + value types, matrix tables, multi-level headers) |
| `src/associator.py` | rule-based resolution ordered by evidence strength: explicit references (Table N / Section N), declared scope ("Sections 3 and 5 do not apply..."), table structure, anaphora, derived objects, role assignment, definitions. Uses the context index (sections, tables) instead of word overlap |
| `src/reconstructor.py` | honours per-association attribute whitelists, inheritance (with review flags), table instances, structured `deadlines`, `definitions` |
| `src/dependency_graph.py` | structural edges from Stage D (derived-from -> PREREQUISITE_OF, "exception to Table N" -> EXCEPTION_TO); exception detection now uses the rule's own wording; sibling table rows never conflict |

## Merge policy (explicit, documented)
* Demonstrative / pronoun subject ("These reviews ...", "It ...") -> **same requirement** (parameters merged).
* Bare derived object ("The results must be retained ...", "Access review records ...") -> **own requirement**, linked
  to its source activity; the actor is inherited only for the bare form and is flagged for review.
* Obligation that points at a table ("within the timelines in Table 1") -> **table rows become the requirements**,
  inheriting actor/modality/action; the pointer sentence is consolidated.
* "documented and retained as per Section 8" -> one requirement; the retention period is resolved from Section 8,
  preferring the rule whose subject matches (specific beats generic default).

## Model additions (all defaulted; old JSON keeps loading)
`RequirementFragment`: fragment_kind, action_lemma/class, derived_stems, anaphors, ref_targets, scope_ref_targets, ...
`ControlRequirement`: `deadlines` (per-column SLA values), `definitions`.

## Tests
`tests/test_requirement_reconstruction_v2.py` + fixture `tests/fixtures/Doc3_security_ops_standard.md`
(requirement spread over 8 sections, 2 matrix tables, cross-references, declared-scope exception, conjoined subjects).
All pre-existing tests still pass.

## Known limits
* Verb lexicon is control-domain focused; unknown verbs are still extracted (surface form) but get class `activity`.
* Prose such as nested conditionals, "either/or" actors and cross-document anaphora with several equally good
  antecedents are resolved to the nearest match and flagged, not guaranteed.
* spaCy is now optional (entities only); validated without a model - run the suite once with `en_core_web_sm` installed.
