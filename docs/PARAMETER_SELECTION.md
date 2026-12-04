# Parameter Selection

## Summary

The study did not use a temperature grid, top-p sweep, seed selection, or
held-out optimization. Parameter handling had three distinct parts:

1. protocol-fixed settings;
2. validation-only implementation refinement;
3. frozen held-out execution.

Keeping these parts separate prevents held-out outcomes from influencing the
release policy.

## Settings Fixed Before Validation

The following values were fixed rather than selected by comparative search:

- temperature: 0.2;
- top-p: 0.9;
- stochastic seeds: 42, 123, 456, 789, and 1024;
- single-call output budget: 512 tokens;
- sequential role budgets: 128 evidence, 96 color, and 288 synthesis tokens;
- numerical tolerance: absolute error at most 0.02 DeltaE00;
- direction stability epsilon: 1e-9.

The three role budgets sum to the 512-token single-call budget. Their allocation
follows the expected output size of each role. No alternative allocation sweep
was recorded, so the public record does not claim one.

## Validation-Only Refinement

Early validation generations used verbose JSON under a 384-token limit and
frequently ended before producing a complete object. The representation was
changed to six labeled, tab-separated lines followed by deterministic parsing
into the typed contract.

Subsequent changes were made only from validation failures:

- normalize whitespace, case, literal TAB markers, and line-wrap boundary errors;
- reject missing slots rather than synthesize them;
- require concise evidence-role fields;
- distinguish explicit negation from an affirmative high-risk statement;
- recognize conditional usage-rights language and research-needed boundaries;
- retain finite material-prescription and historical-color rules;
- route any failed parse or check to deterministic fallback.

The final preflight used VAL-01 through VAL-10 at all five fixed seeds for B4
and B5. This produced 100 workflows and 300 role calls. Held-out cases were not
used for these refinements.

## Executable Policy Replay

data/validation/policy_replay.csv contains 50 sanitized B5 validation decisions.
It contains case identifiers, seeds, and check outcomes, but no source passages,
private ratings, or held-out records.

Run:

    python scripts/replay_validation_policies.py

The script first verifies the complete 10 by 5 validation grid and rejects
duplicates, missing cells, non-validation rows, or unexpected identifiers. It
then reports acceptance and unsafe-acceptance counts for:

- format-only parsing;
- core checks without phrase rules;
- the policy without source-membership checking;
- the full frozen policy;
- the current policy with direction-token checking.

The selection rule is not "maximize acceptance." A candidate must implement the
mandatory schema, numerical, source, and semantic checks and must not accept an
observed validation row marked with a source or semantic violation. Among
eligible candidates, acceptance is reported as an operational characteristic.
The full policy is the frozen selection.

The source-membership invariant is architecture-mandated. The validation table
contains no naturally occurring source corruption, so its value is established
by deterministic mutation tests rather than by a validation effect estimate.

## Held-Out Lock

After the validation freeze, decoder settings, prompts, token budgets, parser,
release rules, case manifest, and seeds were held fixed for the reported
held-out runs. Later analyses replay saved outputs; they do not alter the raw
generations.
