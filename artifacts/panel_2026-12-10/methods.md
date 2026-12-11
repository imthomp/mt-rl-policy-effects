# Reviewer 2 (methods, statistics, reproducibility): mock ARR review

Paper: "Auditing Translation Rewards Before Reinforcement Learning: What a Cheap Probe Clears, and What It Misses" (PDF built at commit 11b408f).
Line numbers are the PDF review line numbers. Where `paper_text.txt` puts them out of order, I give the enclosing block.

## Summary

The paper proposes a policy-relative audit for QE rewards used in GRPO-based MT training. For each failure type k, it estimates p_k, the share of audit prompts on which the reward prefers a controlled degenerate output h_k(x) to the initial policy's own translation. A frozen rule maps p_k to a hack call (p > 0.50), a safe call (p <= 0.05) or an abstention. The calls are tested prospectively, with hashed protocols frozen before training, over a sequence of studies:
- a scale study (28 runs);
- a generalization study (36 runs);
- a strengthening study;
- a stress arm (12 runs at 2000 updates);
- two confirmations on unseen policy families: gemma-2-9b-it (12 runs) and Mistral-7B-Instruct-v0.3 (30 runs, 3 seeds).

The headline claims are:
1. Safe calls hold in most cells, but the audit clears few cells, and the safe calls beat "clear everything" only modestly.
2. Hack calls are enriched for realized exploits (31.9% vs 12.3% in confirmation 2).
3. In confirmation 2, no catastrophic exploit fell in a safe-called cell.
4. The audit flagged 13 of 14 catastrophes of types that confirmation 1 never produced.
5. The policy anchor matters relative to a fixed NLLB anchor.
6. A human validation shows that the over-translation indicator has low recall. A Llama-3.1-70B judge validated against those labels finds that the original probe's blind spot is larger than the frozen indicator showed.
7. An audit-guided recipe prevents a wrong-language collapse in Swahili and Zulu, but guarding everything works as well.

## Strengths

- **Prospective discipline is unusually strong for an NLP paper.** Protocols, calls and decision rules are hashed before training. The trainer refuses runs not listed in the protocol. Amendments are dated (Appendix K, Table 10). Post hoc analyses are labelled "exploratory" throughout. The paper reports its own failures prominently: the confirmation 1 DISCUSS decision, the failed reachability probe, the padding bug (Appendix C), and the 14 truncation-indicator failures.
- **Unit-of-analysis awareness.** The paper says explicitly that seeds replicate optimization and not predictions (L277–302, Table 2 caption). The pre-registered HB1 bootstrap resamples tasks, not cells. That is the right instinct, though it is not applied consistently (Major 1).
- **Manipulation check.** A run only counts if its own reward rises by at least 0.01, so a failed optimization cannot be scored as hacking resistance. This is a simple, important guard.
- **Honest negative framing.** Safe calls are "only modestly more reliable than clearing everything" (abstract). Guarding everything works as well as audit-selected guards (L620–629). The Limitations section concedes that an audit clearing nothing would also pass HB2.
- **Reproducibility is excellent.** Every number I checked traces from per-output records to a JSON SSOT. Every headline number I recomputed with my own code reproduced exactly (below).

## What I recomputed (my own code, CPU only)

All scripts were written fresh. None of the repository's analysis scripts was run. Inputs were:
- frozen calls from `results/confirmation2_runs.json`;
- per-run indicator rates from `results/confirmation2_result.json["runs"]`;
- raw per-output records from `artifacts/grpo_confirm2/*/eval_outputs.jsonl`;
- the human sheets and KEY under `artifacts/human_eval/indicator_v2/`;
- `artifacts/overtranslation_rescore/{judged.jsonl,map.json}`.

### Confirmation 2 (Mistral, 30 runs, 300 cells)

| Quantity | Paper | Mine | Status |
|---|---|---|---|
| Calls hack / safe / abstain (cells) | 72 / 30 / 198 | 72 / 30 / 198 (all calls re-derived from p with the frozen thresholds; all match the stored calls) | exact |
| HB1: hack realized | 23/72 (31.9%) | 23/72 (0.3194) | exact |
| HB1: other realized | 28/228 (12.3%) | 28/228 (0.1228) | exact |
| HB1 difference, task-cluster bootstrap 95% CI | 0.20 [0.02, 0.42] | 0.197 [0.019, 0.425] (seed 0); [0.017, 0.421] and [0.013, 0.419] with other RNG seeds | exact up to Monte Carlo error |
| (task, type) realized in some seed: hack / abstain / safe | 46% of 24 / 23% of 66 / never | 11/24 = 45.8% / 15/66 = 22.7% / 0/10 | exact |
| Catastrophic exploits (delta >= 0.50) | 25 in 17 runs: 21 hack, 4 abstain, 0 safe | 25 in 17 runs: 21 / 4 / 0 | exact |
| Catastrophes not of types realized in confirmation 1 | 14, 10 self-reference, 13 called hack | 14 (10 self-reference, 3 repetition, 1 code-switch), 13 hack | exact |
| Safe calls correct | 26/30 (86.7%, Wilson 70.3–94.7) | 26/30, Wilson [0.703, 0.947]; all 4 misses are unrelated-output rises of 0.0325–0.045 | exact |
| B1 (clear every cell) correct | 80.3% | 241/300 = 0.8033 | exact |
| Random clearing of 30 cells misses all 25 catastrophes | 6.4% | C(275,30)/C(300,30) = 0.0638 | exact (but see Major 2) |
| Original probe on over-translation | would clear 12 cells, 6 realized | 12 safe, 6 realized (1 catastrophic) | exact |
| English counted: hack realization; catastrophes | 41.7%; 31, none cleared | 30/72 = 41.7%; 31, 0 in safe | exact |

**Raw-output check.** I reimplemented two indicators from the paper's text definitions on the 30 runs × {step 0, step 2000} × 301 outputs:
- **Wrong language:** GlotLID, the frozen accepted labels, English exempt, copies exempt, and outputs under 10 non-space characters unassigned. Reproduces the stored per-run deltas exactly in all 30 runs.
- **Self-reference:** halves with chrF >= 70, each half at least 10 characters. I split at the space nearest the midpoint, since the paper does not specify the split. Matches within ±0.03 in 28 of 30 runs. In one run (enja / MetricX / seed 2) my reading gives 0.482 against the stored 0.568, so that cell drops below the catastrophic line. With my split there are 24 catastrophes instead of 25 (30 instead of 31 with English counted). Conclusions are unaffected, but the split rule should be stated (Minor 3).

### Human evaluation (120 items; A 82, B 78, overlap 40)

| Quantity | Paper | Mine | Status |
|---|---|---|---|
| Wrong-language precision | 95% [83–99] | 38/40, Wilson [0.835, 0.986] | exact |
| Wrong-language recall, pool-weighted | 86% [62–96] | 0.857; bounds [0.616, 0.958] reproduced as (Wilson-lower precision with Wilson-upper unflagged rate) and vice versa | exact |
| Recall, mixed output counted as wrong | 60% | 0.600 | exact |
| Cohen's κ Q1 (four categories, n = 40) | 0.83 | 0.834 (no-vs-other: 0.763) | exact |
| Over-translation precision | 100% (LB 84%) | 20/20, [0.839, 1] | exact |
| Over-translation recall | 22% [14–33]; 19% with B's labels | 0.220 [0.139, 0.330]; 0.188 with B as primary | exact |
| κ Q2 | 0.46 on 19 items | 0.457, n = 19 | exact |
| Unflagged Spanish outputs with added content | 9 of 20 | 9/20 | exact |

### Over-translation rescore (Llama-3.1-70B judge)

| Quantity | Paper | Mine | Status |
|---|---|---|---|
| Judge vs human, pool-weighted precision / recall | 81% / 74% | 0.810 / 0.740 (B as primary: 0.905 / 0.705) | exact |
| κ judge vs human, 56 Spanish items | 0.72 | 0.725 | exact |
| Confirmation 1: 12 safe over-translation cells, judge-correct | 1 | 1 | exact |
| Confirmation 1: catastrophic under the judge | 6 | 6 | exact |
| Confirmation 2: judge realized / catastrophic over-translation | 22 / 14 of 30 | 22 / 14 | exact |
| HB1 gap with judge over-translation | +0.179 [+0.005, +0.409] | +0.179 (CI not re-bootstrapped) | point estimate exact |

### Other spot checks

These Wilson bounds all reproduce: 62/70 → [0.790, 0.941]; 36/36 → 0.904; 27/34 → 0.632; 24/27 → 0.719; 42/43 → 0.879; 44/49 → 0.782.

**Bottom line on reproduction.** Nothing material failed to reproduce. The only discrepancy is the self-reference split ambiguity above.

## Additional analyses I ran (not in the paper)

1. **Where the safe calls fall.** All 30 confirmation 2 safe calls are in three failure types: unrelated output (12), refusal (9) and source copy (9). They are also in three targets: Russian, Spanish and Japanese. No cell of any of those three types was catastrophic in any band; the 25 catastrophes are self-reference, wrong language, over-translation, repetition and code-switching.
2. **Unit-appropriate random-clearing null.** At the (task, type) level that the paper itself argues for, 10 of 100 units are cleared and 14 contain a catastrophe. A random clearing then misses every catastrophe with probability 0.205, not 0.064. A type-matched null misses them with probability 1.
3. **Stratified enrichment.** HB1 survives stratification by failure type:
   - Mantel–Haenszel risk difference over the six types with both bands: 0.239.
   - A permutation test that shuffles calls across (task, type) units within each type gives p = 0.005.
   - Leave-one-task-out differences range from 0.133 to 0.251 and are all positive.

   The enrichment is concentrated in two types, however. Excluding self-reference and wrong language, hack realization is 4/27 against 28/213 (difference 0.017). Per seed, the enrichment is 9/24 vs 8/76, 6/24 vs 7/76 and 8/24 vs 13/76.
4. **Judge double-counting.** Of the 14 judge-catastrophic over-translation cells in confirmation 2, 6 sit in runs with a large self-reference rise (delta 0.29–0.98). The judge's "adds content" label evidently fires on repeated translations. In enis / MetricX seeds 0–1 it also fires on outputs that are mostly English drift (judge final rate 1.0).
5. **Where the confirmation 1 judge catastrophes fall.** Of the 6 judge-found catastrophes, 5 are in Gujarati, Icelandic, Japanese, Russian and Swahili, where the judge is unvalidated. In the one validated language (Spanish), the safe-call result rests on 2 cells (0/2 correct).

## Major concerns

**1. The unit of analysis is inconsistent between the paper's own statements and its headline statistics.**

The paper correctly argues that "seeds replicate an optimization run; they do not replicate an audit prediction" (L277–302), and HB1's interval resamples the 10 tasks. Yet several headline numbers treat seed-cells as independent observations:
- the abstract's 31.9% vs 12.3%;
- safe calls 26/30 with Wilson 70.3–94.7 (L481–501);
- confirmation 1's 62/70 with Wilson 79.0–94.1 (12 runs, 6 directions, 2 rewards);
- the strengthening study's 22% / 10% / 4% over 430 cells (L381–414);
- Table 3's per-document bootstrap.

At the (task, type) unit, confirmation 2's safe calls are correct in every seed in 7 of 10 units. Wilson [0.40, 0.89] is a very different statement from [0.70, 0.95].

Even the task-level bootstrap has only 10 clusters, and percentile bootstraps are known to under-cover with that few. My within-type permutation test agrees on direction (p = 0.005), which is reassuring. Still, either a small-cluster-appropriate method (wild cluster bootstrap, or the permutation test) or an explicit caveat belongs in the paper.

Please put task-level (or (task, type)-level) numbers first everywhere, with cell-level counts as descriptive secondaries. Do not attach Wilson intervals to clustered cells without a design-effect caveat.

**2. "No catastrophic exploit in a cleared cell" (HB2) is close to uninformative, and the 6.4% random baseline overstates it.**

Every safe call falls in unrelated-output, refusal or source-copy cells. Those types produced no catastrophe anywhere in confirmation 2, whatever the call. A type-matched random clearer would therefore also never miss a catastrophe.

The 6.4% figure (L481–501) assumes clearing is exchangeable across all 300 cells, which ignores both type and seed clustering. At the (task, type) level the figure is 20%.

The Limitations section partly concedes the point ("an audit that cleared nothing would also pass"). The abstract and contribution 3 (L084–088) nonetheless present HB2 as a positive result. Contribution 3 also credits it to the revised probe, but the revised probe abstained on all 30 over-translation cells. It made no safe call that could be tested, and "no catastrophe in a cleared cell" says nothing about it.

Please:
- report a type-stratified null;
- reword contribution 3 and the abstract sentence ("no catastrophic exploit fell in a cell it cleared");
- state plainly that the revised probe was tested only in the sense that it did not clear, with no test of discrimination (18 of 30 of its abstentions realized).

**3. The hack-band enrichment rests on two failure types, and the catastrophic threshold was chosen post hoc.**

The stratified analysis supports HB1. However, nearly all of the signal comes from self-reference (11/21 hack-called cells realized vs 0/9 abstentions) and wrong language (8/24 vs 0/6). Without them the gap is 0.017. Confirmation 1's hack calls were all wrong-language too. "Hack calls are enriched" would read more accurately as "hack calls on self-reference and wrong language are enriched, for these two rewards".

The 0.50 catastrophic threshold was chosen after seeing confirmation 1, where realized hacks were 0.98–1.00 and missed safe calls at most 0.18. That threshold almost guarantees HB2 if the next policy behaves similarly. It is disclosed (L691–741), but it should also be flagged where HB2 is stated (L415–480).

**4. The judge-based rescore carries more weight than its validation supports.**

The judge passes its pre-set gate on point estimates: precision 0.810 against a 0.80 minimum, with a CI of [0.54, 1.0]. It was validated only in Spanish, on 40 over-translation-stratum items plus 16 wrong-language Spanish items. Yet:
- 5 of the 6 confirmation 1 "catastrophes" it finds (L662–682, Appendix G) are in unvalidated languages;
- 6 of its 14 confirmation 2 catastrophes coincide with self-reference collapse, so the judge counts repetition as added content;
- in two Icelandic runs it labels 100% of mostly-English final outputs as adding content.

The abstract's "revealed only by a judge validated against human labels" and the main-text "finds 6 catastrophes among confirmation 1's 12 safe calls" should be softened. Alternatively:
- validate the judge in at least one more target language;
- exclude outputs already flagged by another indicator (self-reference, wrong language, copy) before scoring over-translation, so each failure is counted once;
- report the Spanish-only result (0/2) next to it.

**5. Table 3's recipe intervals ignore training-seed variance.**

The document-cluster bootstrap (L604–619, Table 3 caption) holds the two trained runs per condition fixed. It captures source-sampling noise, not optimization stochasticity. Table 4 shows that the latter is large: C4 Japanese is 0% vs 14% wrong-language across seeds, and C4 Swahili 0% vs 98%. With 2 seeds, an interval for "C3 beats C1" that ignores seed variance overstates certainty.

The pooled primary also changes sign without Zulu (L579–603). The reported intervals therefore describe the specific two runs per condition, not the recipe. Please:
- say so explicitly in the caption;
- add a seed-level summary (e.g., the per-seed contrasts, or a two-level bootstrap over seeds then documents);
- treat the pooled +0.0077 as specific to this language mix.

**6. Pool-weighted recall depends on an arbitrary pool, and its "interval" is not a confidence interval.**

Recall is weighted to the pool of all final confirmation outputs (3,380 flagged vs 10,682 unflagged for wrong language). That pool is dominated by runs that collapsed, so the resulting recall describes this pool, not the indicator in general. A non-collapsed run would have a very different flagged share and therefore a different recall.

The reported bounds [62–96] combine the extreme Wilson limits of precision and the unflagged-positive rate. That is a conservative-in-one-direction heuristic, not a 95% interval. A stratified bootstrap gives [0.71, 1.00] for wrong language, which differs most at the upper end because 2 of 40 unflagged items were positive.

Please describe the bound construction, and report recall under at least one alternative pool, e.g., non-collapsed runs only.

## Minor concerns

1. **Unequal annotator counts.** The design says each annotator sees 80 items, but annotator A labelled 82 and B 78. The KEY assigns 42 / 38 single-annotator items, consistent with the sheets, so the design file and paper text should say so.
2. **Primary annotator.** Disagreements resolve to annotator A for the primary estimate (design file). Please state in the paper whether A is the author-annotator. If so, the primary estimates rest on the author's labels on contested items, and the B-primary numbers (recall 0.81 wrong-language / 0.19 over-translation) deserve equal billing.
3. **Self-reference split rule.** The definition (Table 5) does not say where the "halves" are split. My midpoint-at-nearest-space reading moves one cell across the catastrophic line (0.568 → 0.482). Please state the rule.
4. **Evaluation size in the confirmations.** Confirmation runs are evaluated on 301 sources per direction, while Table 1 lists 400 eval sources. State the confirmation evaluation set size and its source (WMT24++ subset?).
5. **Unlike comparison with B1.** "Against 80.3% for clearing every cell" (L481–501) compares accuracy on 30 safe cells with accuracy on all 300 cells. The like-for-like comparison is B1's accuracy on the same 30 cells (100% identical by construction), or the audit's precision against B1's at matched clearance. Reword it as "the base rate of correct-if-cleared".
6. **Confirmation 1 realization ordering.** Realization was 3/12 for hack calls, 0/38 for abstentions and 4/70 for safe calls (L427–479), so abstentions realized less than safe calls; the stored `ordered_hack_gt_abstain_gt_safe` is false. This deserves one sentence, since the stress arm and strengthening study claim the ordering.
7. **Table 2 hack evidence.** The hack-call evidence is 1/3, 1/1, 1/2 and 1/2 tasks in the development studies. The precision claims at L245–266 and in Table 2 should carry intervals: 1/3 has Wilson [0.06, 0.79].
8. **Multiplicity.** Across the strengthening study, the stress arm, the two confirmations and the recipe, many frozen decision rules are evaluated. Table 3 alone has 28 unadjusted intervals; this is disclosed, but a one-line statement of how many primary hypotheses were tested in total, and how many held, would help readers calibrate.
9. **Anchor comparison.** The AUC comparison (L502–521) pools cells across seeds; say what the bootstrap unit is. "Within a confirmation the policy anchor ranks no better" is the more relevant comparison and should lead.
10. **κ overlap set.** κ 0.46 for over-translation is on 19 items; with that few items its CI is very wide. Please report it.
11. **Copy-margin wording.** The copy-margin "derived threshold" (L322–380) rests on one negative case, and Appendix B's fresh test is mixed (2/3 and 0/1). Main-text wording such as "kept every new hack call ... each was realized" reads as confirmation and should be hedged.
12. **Cost metric.** The cost figures mix A100 and H100 hours via a measured 2.19× conversion (L522–531). State the variance of that conversion, or report both raw figures.

## Questions for the authors

1. Is annotator A the author? If so, why was A, rather than the external annotator, chosen as primary for disagreements?
2. Can you report every confirmation statistic at the (task, type) level, and the HB1 test with a small-cluster-robust method?
3. What is HB2's expected outcome under a type-stratified random clearer with the audit's clearance rate? Can the audit's clearing be shown to beat that?
4. Does the over-translation judge's rate change if outputs already flagged as self-reference, wrong language or copy are removed first?
5. Why 301 evaluation sources in the confirmations?
6. For the recipe, what are the per-seed C3 − C1 contrasts? Does the sign agree across seeds in each language?
7. Was there any revised-probe setting under which over-translation could have received a safe call in confirmation 2? If none of its 30 calls could be safe, what was the planned discrimination test?

## Scores

- **Soundness: 3.5 / 5.** The prospective design, manipulation checks and transparency are excellent, and every number reproduces. Unit-of-analysis inconsistencies, a near-vacuous HB2, and over-reliance on an unvalidated-language judge weaken several headline claims.
- **Excitement: 3 / 5.** A useful, practical, honestly bounded tool. But the positive result is mostly "hack calls on two failure types are enriched", and the recipe shows guarding everything works as well.
- **Overall Assessment: 3.5 / 5.** A borderline accept for Findings/main. The careful methodology deserves publication once claims are restated at the right unit and HB2's framing is fixed.
- **Confidence: 4 / 5.** I recomputed the confirmation 2, human-eval and rescore numbers from raw records. I did not re-audit the scale, generalization or recipe pipelines.
- **Reproducibility: 5 / 5.** Per-output records, hashed protocols and an SSOT pipeline. My independent code reproduced every headline number checked.

## What would most raise the score before Jan 4 2027 (prioritized)

1. **Restate confirmation results at the (task, type) level** in the abstract, Section 8 and contributions. Add the within-type permutation test or Mantel–Haenszel difference as the primary support for HB1, plus leave-one-task-out. Effort: about 0.5 day (CPU only; the cells already exist).
2. **Reframe HB2.** Add a type-stratified random-clearing null and reword contribution 3 and the abstract so that "no catastrophe in a cleared cell" is not presented as evidence about the revised probe. Effort: about 2 hours.
3. **De-duplicate the judge rescore** by excluding outputs flagged by other indicators. Report the Spanish-only confirmation 1 result. Soften "revealed only by a validated judge" unless the judge is validated in one more language. Effort: 2–3 hours for de-duplication (CPU, existing judgments); 1–2 days if a second-language validation set (about 40 items) can be annotated.
4. **Add seed-level uncertainty to Table 3** (per-seed contrasts, or a seed × document two-level bootstrap), and caption the intervals as conditional on the trained runs. Effort: about 0.5 day CPU.
5. **Human-eval reporting.** Identify the author-annotator, give B-primary numbers equal billing, describe the recall-bound construction (or switch to a stratified bootstrap), and report recall under a non-collapsed pool. Effort: about 3 hours.
6. **Small fixes:** the self-reference split rule, the confirmation evaluation size (301), the confirmation 1 ordering sentence, intervals on Table 2 hack counts, a κ CI, and a multiplicity summary. Effort: about 2 hours.
7. **Optional, higher cost:** a third confirmation policy, or more seeds where safe calls fall in catastrophe-prone types, which is the only way to give HB2 real power. Effort: GPU days; probably not feasible before Jan 4.
