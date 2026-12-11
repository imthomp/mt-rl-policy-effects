# Mock ARR panel, 2026-12-10: triage

Draft reviewed: commit 11b408f. Reviews: domain.md, methods.md, ac.md.

| Reviewer | Soundness | Excitement | Overall | Confidence | Repro |
|---|---|---|---|---|---|
| Domain | 3 | 2.5 | 2.5 | 4 | 4 |
| Methods | 3.5 | 3 | 3.5 | 4 | 5 |
| AC (meta) | 3.5 | 2.5 | 3.0 (Findings) | 4 | n/a |

Previous panel (12-03) averaged about 3.0, so the score hasn't moved. The methods reviewer reproduced every number with their own code. The one exception is the "halves" definition for self-reference: their reading gives 24 catastrophic, not 25.

## Verified consensus issues

1. **Safe calls don't beat a type prior.** Clearing refusal, preamble, truncation and unrelated in every run gives 120 cells, 113 correct (94%) and 0 catastrophic. The audit's 30 safe calls are 87% correct. Every safe call falls in a type that was never catastrophic, so "no catastrophe in a cleared cell" carries no information. *Verified from confirmation2_result.json.*
2. **No evidence the audit beats guarding all 10 types.** C5 ≈ C3. The argument that a guard list built from past failures would miss them is a straw man. self_reference was already in our strengthening protocol, frozen 2026-11-25T02:42Z, before confirmation 2, and Liu et al. document it too. *Verified.*
3. **The judge rescore is overweighted.**
   - The judge was validated on Spanish only, but 5 of the 6 confirmation 1 judge catastrophes are in Gujarati, Icelandic, Japanese, Russian and Swahili. Only 1 is Spanish.
   - The judge counts self-repetition as added content. Of the 14 confirmation 2 judge catastrophes, 6 are in runs with a catastrophic self-reference collapse, and 7 are in runs where self-reference was realized.
   - *Verified.*
4. **The unit of analysis is mixed.** Headline numbers count seed×cell, which is fine, but the paper should say so and report within-type results. HB1 holds within type (permutation p = 0.005), driven by self-reference and wrong language. (Methods reviewer)
5. **The abstract overclaims.**
   - "Anchoring matters": the paper shows no gain within a single confirmation.
   - The no-catastrophe headline is given without coverage context.
   - "Held throughout" is false.
   - The judge claim doesn't say it was validated in Spanish only.
   - "Frozen test" sits awkwardly with a catastrophic threshold chosen post hoc.
6. **Kocmi 85% mapping:** drop it. (AC m5; I had flagged it earlier.)

## A. Text fixes (I can do these without a decision)

- Checklist:
  - B5: fix the pointer (Table 1 doesn't list languages).
  - B6: add the training-set size: 1,422 OPUS-100 English sentences, 5–60 words. Needs a macro.
  - C1: add total compute.
  - C2: fix the overclaim, or add the confirmation settings, the Llama/Gemma/Mistral parameterization and the training-set size to the hyperparameter appendix.
  - D5: remove "fluent".
  - Change "released repository" to "supplementary material".
- Define "mechanistic rule" and "fixed-rule grid" where they first appear.
- Give counts alongside percentages.
- Add a sentence on the unit of analysis.
- Make the self-reference "halves" definition explicit so it reproduces 25.
- Move the exposure analysis out of related work and into the results or the discussion.
- Case-protect bib titles: WMT24++, Mistral, "Helping or Herding?".
- Add a non-self citation next to Thompson 2026.
- Delete the Kocmi sentence.

## B. Cheap exploratory analyses (CPU only, minutes)

- **B3 type-prior baseline:** pick "clear" types from **development data only** (confirmation 1 plus calibration), then score them on confirmation 2. Label it exploratory.
- **B0 guard-all row,** plus a confirmation 2 summary table comparing the audit, B1, the fixed anchor, B3 and B0. This is the AC's main presentation request.
- **Within-type HB1** (permutation test), reported next to the pooled result.
- **Judge rescore with self-repetition separated:**
  - Exclude, or flag, over-translation cells in runs where self-reference was realized.
  - State the confirmation 1 judge result as resting on a Spanish-only validation.

## C. Framing decisions (Isaac)

1. **Title and abstract reframe.** Proposed direction: a prospective test of a cheap reward probe.
   - What survives: hack calls are enriched for realized hacks (HB1, also within type), and the methodology lessons hold (policy anchoring, manipulation checks, human-validated indicators).
   - The honest negatives: safe calls don't beat a type prior, and selectivity didn't beat guarding everything.
   - Candidate title: "A Prospective Test of What a Cheap Reward Probe Catches and Misses".
2. **Hedge or drop:**
   - "anchoring matters"
   - the no-catastrophe headline (keep it only together with the type-prior comparison)
   - the judge sentence in the abstract
3. **Restructure:** state H1/H2 in the intro, collapse Sections 5–7, shrink the recipe section. This is the AC's request, and it frees space for the summary table.

Recommendation: do A and B now, then reframe per C. The B results decide how strong the safe-call claim can be.

## Status (2026-12-10, later)

Done:
- All of A.
- All of B, in src/analyze_decision_baselines.py (SSOT `decision_baselines`, Table 3) and in the panel checks (SSOT `confirmation2_panel_checks.panel_2026_12_10`).
  - The development-only type prior clears 14 catastrophes and loses 11 of 30 runs. The audit loses 0, and the fixed anchor loses 3.
  - The hindsight prior is shown and labelled as not deployable.
  - Break-even: the audit beats guard-all only when g > 0.18% of a run, and beats the fixed anchor while g < 2.2%.
  - Within-type HB1: permutation p = 0.005. Leave-one-task-out differences range from +0.13 to +0.25.
  - Judge: 7 of 14 confirmation 2 catastrophes fall in runs where self-reference did not realize. Only 1 of the 6 confirmation 1 catastrophes is in Spanish.
- C items done as text fixes: the abstract and contributions are rewritten without the overclaims. The generalization diagnostics, exposure and batch-size check moved to Appendix F, and the language-gate detail moved to Appendix J.
- An external reviewer's points (pasted by Isaac) are covered: operating characteristics, baselines, the catastrophic definition (glossary) and the decision analysis.

Open (Isaac):
- Title reframe.
- Whether to run a small third confirmation with another RL algorithm or reward family, to address generalization.
