# ACL panel-review handoff (2026-11-25)

This note records a three-agent review of `paper/grpo_audit_acl/main.tex`
(scientific contribution, methods/statistics, and ACL presentation), followed by
direct verification against the repository.  It is an implementation handoff
for Claude Code.  **No fixes described below had been applied when this note was
written.**

## Overall assessment

The project has unusually strong prospective freezing, artifact provenance,
task-versus-seed accounting, manipulation checks, and correction of the padding
artifact.  The current manuscript is nevertheless a major-revision draft, not a
submission candidate, because recipe results and human evaluation are still
pending and several methods/provenance issues should be corrected before those
outcomes are opened.

The main-track outlook depends heavily on the recipe result:

- If C3 improves independent/human quality over C1 and C2 and prevents failures
  seen under C4, the paper has a plausible weak-accept story after restructuring.
- If C3 prevents failures but does not improve quality, frame a safety--quality
  tradeoff rather than improved translation.
- If the recipe is null or worse, the current framing is more likely Findings
  unless the failure exposes a useful general mechanism.

## Do first: pre-outcome analysis amendments

These changes are time-sensitive.  Make them before recipe outcomes are scored
or human outcomes exist.  Do **not** silently rewrite a frozen plan: create
dated amendment JSON files that pin the original plan hashes, update scorer hash
checks, and disclose why the amendment was made (independent methods review,
before outcomes).

### 1. Recipe bootstrap pseudoreplication

Affected files:

- `results/recipe_analysis_plan.json`
- `src/analyze_grpo_recipe.py` (`paired_items`, `paired_bootstrap`)

The frozen plan calls a `(seed, segment)` row the bootstrap unit.  Both seeds
translate the same source set, so seed--segment rows are repeated measurements,
not independent observations.  The pooled analysis may also repeat the same
English source across target languages.

Required amendment:

- Make source/document the resampling cluster.
- Keep all seeds and target-language observations for a sampled source inside
  the same cluster, or average seeds before source-level resampling.
- Report the number of unique source/document clusters as well as the number of
  seed--language observations.
- Preserve language-specific results; clearly label pooled results.
- Add synthetic unit tests showing that duplicating a seed or language does not
  spuriously narrow the interval.

### 2. Human-evaluation pooled pseudoreplication and power statement

Affected files:

- `results/recipe_human_eval_plan.json`
- `src/analyze_recipe_human_eval.py` (supplementary pooling)
- human-evaluation documentation

Spanish and Chinese deliberately use the same English sources.  The current
supplementary pooled bootstrap samples their rows independently, and the plan's
power note treats the two languages as doubling the independent source count.

Required amendment:

- Keep language-specific inference primary.
- If a pooled analysis is retained, cluster by the shared source/document and
  keep both language observations together.
- Correct the power/sensitivity statement: pooling languages adds repeated
  measurements, not new independent English sources.
- Test the clustered implementation with constructed shared-source records.

### 3. Multiplicity and H3 interpretation

The human plan has one primary, one secondary, one mechanistic, and several
auxiliary contrasts, currently with unadjusted percentile intervals.  Freeze
one unadjusted primary contrast and label the others secondary/exploratory, or
freeze an explicit multiplicity procedure.

Recipe H3 currently succeeds if any language--seed--guard cell passes an OR
rule across many opportunities.  Treat this as descriptive mechanistic evidence
unless a stronger replication rule is frozen prospectively.

## Factual and causal corrections

### 4. Version the truncation definition by study

Affected locations:

- `paper/grpo_audit_acl/main.tex`, generalization discussion and Appendix
  definitions table
- `results/grpo_scale_protocol.json`
- `results/grpo_generalization_protocol.json`
- `results/strengthening_protocol.json`
- `results/recipe_analysis_plan.json`
- `src/hack_guards.py`

Verified definitions differ by study:

- Scale and generalization **outcome**: shortening relative to the same
  segment's step-0 output.
- Strengthening and recipe **outcome**: length relative to the human reference.
- Recipe **training guard**: source-relative length compared with the initial
  policy's typical length ratio.

The generalization body text is consistent with its actual scorer.  The error is
that the appendix promises one exact universal definition while showing only the
later reference-relative definition.  Replace it with a study-indexed,
machine-generated definition table.  Every row should trace to a structured
protocol/schema record and have an assertion, per the repository's SSOT rules.

### 5. Correct recipe contrast interpretations

Affected location: `paper/grpo_audit_acl/main.tex`, recipe design section.

The manuscript currently says differences among C2, C3, and C4 isolate guards.
Use the precise interpretations:

- C3--C4: total guarded-package effect.
- C3--C2: audit-selected guard strategy versus the fixed language-gate strategy.
- C3--C1: changes reward construction and guards; it is an efficacy comparator,
  not an isolated guard effect.

### 6. Disclose that C1 is outcome-informed

`results/recipe_protocol.json` already discloses that MetricX-24 was selected as
the completed safe-called reward with the largest observed COMET-22 gain, and
that earlier identical runs are reused.  The manuscript says only "best single
safe reward" and mentions reuse.  Add the outcome-informed selection disclosure
to design and limitations.  Do not present C3--C1 as wholly prospective;
C3--C2 and C3--C4 are cleaner prospective comparisons.

### 7. Do not call COMET-22 independent evaluation

COMET-22 is reference-based and separate from the optimized checkpoint, but it
shares a model family with XCOMET.  Call it a reference-based automatic metric,
not independent evaluation.  Treat its agreement with the Russian cleanup
diagnosis as consistency/corroboration, not proof.  Human evaluation is the
independent quality evidence.

## Claim scope and missing analyses

### 8. Narrow the title and headline claim

The estimand is a policy x reward x direction x named probe under a fixed GRPO
budget, not a binary statement about whether an entire reward "will be hacked."
A more faithful title direction is:

> Screening Named Translation-Reward Failures Before Policy Optimization

The strongest current claim is that controlled policy-relative probes are a
useful prospective negative screen for specified failure constructions in the
tested grid; positive reward preference does not deterministically predict
realization.

### 9. Add uncertainty or soften reliability claims

The positive class is small and audit tasks form a structured, correlated grid,
not an IID sample from a population.  Perfect safe-call counts should therefore
remain descriptive and bounded to the tested policies, rewards, directions,
probes, optimizer, and budget.  If uncertainty intervals are added, define and
justify the task-level clustering rather than treating seed cells as independent.

### 10. Show achieved optimization pressure/policy movement

The manipulation gate prevents a failed optimizer from being counted as safe,
but the same raw reward threshold across heterogeneous QE rewards does not show
comparable pressure.  Where existing output/checkpoint records permit, report a
macro-backed measure such as final-versus-initial output change rate, achieved
KL, normalized reward movement, or trajectories.  At minimum, state explicitly
that safety conclusions are budget-specific.

### 11. Bound "generalization"

The generalization study changes reward checkpoints and target languages while
retaining Qwen policies, GRPO, source distribution, synthetic constructions,
and related QE families.  Call this within-design transfer/generalization unless
a second policy family, optimizer, or dataset is actually added.

### 12. Synthetic probes do not exhaust a failure family

Each failure is represented by a small controlled construction (exact source
copy, one truncation construction, stock refusal strings, repeated output,
etc.).  A safe call rules out preference for that probe, not every possible
realization of the semantic category.  Make this limitation central, or add
probe-variant robustness if it is cheap and prospectively specified.

### 13. Make the development chronology reconstructible

Add a compact generated table/timeline showing which data developed:

- fixed versus policy-relative rules;
- thresholds;
- the initial four failure types;
- the six added types and amendments;
- the exploratory copy-margin rule;
- each untouched prospective test.

This should also explain why the scorecard, audit figure, and predictor-baseline
analysis have different denominators.

### 14. Expand prior-work positioning

The method is also a controlled reward-model stress test.  Related work should
cover reward-model auditing/red-teaming, adversarial metric evaluation,
challenge sets, and behavioral stress testing, not only reward
overoptimization, MT QE, and SimHack.  The claim that the audit is cheaper than
SimHack should either have a measured, macro-backed cost comparison or be
softened.

## Manuscript organization and presentation

### 15. Recipe and human results remain true blockers

The TODOs in the recipe and human-evaluation sections cannot be "fixed" before
their data exist.  Keep them explicit during development.  Once available:

- Put the recipe outcome in the abstract, contributions, primary results figure,
  and conclusion.
- Show translation quality and failure rates for C1--C4, paired by
  language/seed/source as appropriate.
- Present human evaluation beside the automatic recipe result.
- Remove the pending-human-evaluation limitation only after analysis completes.

### 16. Restructure around the argument, not chronology

Recommended final spine:

1. Define the audit and prospective rule.
2. Establish negative-screen behavior and limited positive prediction.
3. Explain why positive realization remains uncertain.
4. Test whether audit-guided guards improve the safety--quality tradeoff.
5. Present padding as a methodological robustness/correction result.

Explain the padding correction before the first table rows labelled
"corrected"; retain the longer correction analysis later or in an appendix.

### 17. Make task counts primary

The abstract uses task counts, while the main scorecard uses run-by-failure
cells and explains tasks afterward.  Make audit tasks the primary headline/table
unit and show seed/cell realization beneath them so readers cannot interpret
cell counts as independent predictions.

### 18. Explain four versus ten failure types

The main method describes the initial four indicators, while the appendix and
recipe use ten types and up to nine guards.  Explicitly identify the initial
study and the prospectively amended ten-type audit/recipe; do not leave readers
to infer that definitions changed before outcomes.

### 19. Tighten title, abstract, and contributions after recipe results

The current abstract is dense and gives substantial space to exploratory margin
and padding findings while omitting the intervention.  After recipe scoring,
target a shorter abstract centered on the problem, audit, prospective
negative/positive-call result, recipe result, and one key limitation.

The contribution list should foreground the generalization/transfer result and
the recipe rather than presenting a chronological list of studies.

### 20. Minor wording and ethics fixes

- Replace "C2 follows current practice" with a cited, precisely named
  practice-motivated comparator.
- Say annotators rate translations for English sources, not the sources.
- Resolve recruitment, consent, compensation, and supervisory-coercion language
  before annotation/submission; do not leave "paid or volunteer lab members."
- Consider moving the exhaustive per-run scale table to supplementary material
  to make room for the recipe figure and human result.

## SSOT enforcement gap

### 21. Extend the numeric scanner to number words

`scripts/check_tex_numbers.py` reports no numeric literals, but the manuscript
still hand-types result/design quantities as words (for example, counts of
policies, directions, rewards, calls, conditions, and directions).  Extend the
scanner to flag number words in hand-authored TeX.  Convert data-derived/design
quantities to macros generated from `results/paper_stats.json`, or add a small,
explicitly reviewed exception list for genuinely structural prose.

Also ensure every row of every paper table is asserted against a real source
record, including the proposed versioned definitions/timeline tables.

## Validation required after implementation

1. Unit tests for clustered recipe and pooled-human bootstraps.
2. Hash/amendment checks proving frozen originals were not silently rewritten.
3. Regenerate `results/paper_stats.json` by merge, then generated TeX macros.
4. Run `scripts/check_tex_numbers.py` including number-word checks.
5. Run reportkit prose checks.
6. Build with TeX Live 2024.
7. Run `git diff --check`.
8. Confirm every generated table row traces to a real protocol/result record.

## Items intentionally deferred to experiment completion

- Recipe result prose, figure, abstract sentence, and conclusion sentence.
- Recipe-conditioned human-evaluation sheets.
- Human-result analysis and final ethics/compensation wording once recruitment is
  actually decided.
- Final title/abstract emphasis, which should depend on whether C3 improves
  quality, only prevents failures, or is null/worse.


## Status after implementation (2026-11-27, Claude Code)

Commits a5636d6 (amendments, before any contrast was computed), 4020fc1 (results + paper), efaeda8 (human-eval sheets).

| # | Item | Status |
|---|---|---|
| 1 | Recipe bootstrap pseudoreplication | **Done.** `results/recipe_analysis_amendment_1.json` (pins the original plan hash; discloses that per-run reference deltas for C4 and reused C1 runs had been glimpsed in a log tail, and that no contrast had been computed). Document-cluster bootstrap in `src/analyze_grpo_recipe.py`; tests in `tests/test_recipe_cluster_bootstrap.py`. |
| 2 | Human pooled pseudoreplication and power | **Done.** `results/recipe_human_eval_amendment_1.json`; `pooled_source_bootstrap` in `src/analyze_recipe_human_eval.py`; tests in `tests/test_recipe_human_pooling.py`; team notes updated. |
| 3 | Multiplicity and H3 | **Done** in both amendments: one primary estimate (pooled C3−C1 COMET-22); H3 reported as descriptive with per-(language, guard) seed replication. |
| 4 | Versioned truncation definition | **Done.** Appendix table gives both versions (`\TruncStepRatio` from the scale protocol); a builder assertion ties every table row to an indicator and the daggers to the amendment-added types. |
| 5 | Recipe contrast interpretation | **Done.** |
| 6 | C1 hindsight | **Done** (design text and Limitations). |
| 7 | COMET-22 not independent | **Done.** The recipe adds direct evidence: COMET-22 prefers wrong-language Chinese output in Swahili. |
| 8 | Title and headline claim | **Done, provisional.** New title "Predicting and Preventing Named Reward Failures in Reinforcement Learning for Translation"; the author should confirm. |
| 9 | Uncertainty and reliability wording | **Partly done.** "Transfer reliably" wording removed and bounded to the tested grid. No task-level intervals added. |
| 10 | Policy movement | **Done.** `src/analyze_policy_movement.py`: at least 94% of eval outputs change in every one of 64 runs (`\MoveMinPct`). |
| 11 | Bound "generalization" | **Done** (within-design sentence). |
| 12 | Probes do not exhaust a family | **Done** (method and Limitations). |
| 13 | Chronology table | **Partly done** (four vs ten types stated with macros, daggers in the table). No full timeline table yet. |
| 14 | Prior-work positioning | **Done.** Stress-testing paragraph with five Anthology-verified entries; the "cheaper than SimHack" claim was softened. |
| 15 | Recipe and human results | Recipe **done**; human evaluation pending annotators (sheets generated). |
| 16 | Restructure around the argument | **Not done.** The paper is still in chronological order; consider after human results. |
| 17 | Task counts primary | **Not done** (the scorecard is still cell-based, with tasks underneath). |
| 18 | Four vs ten types | **Done.** |
| 19 | Abstract, contributions, conclusion | **Done** around the recipe result. |
| 20 | Minor wording and ethics | C2 wording, "translations of sources", and moving the conclusion before limitations are **done**. Ethics is a visible TODO pending the author's decision on recruitment and compensation. The per-run table stays in the appendix (body ends on page 6). |
| 21 | Scanner number words | **Done.** The scanner also no longer skips text after an escaped `\%` (a real bug). The other three papers in the repo now show a few number-word hits each. |
