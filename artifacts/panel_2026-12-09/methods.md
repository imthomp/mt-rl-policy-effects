# ARR review: Reviewer 2 (experimental methods, statistics, reproducibility)

**Paper:** Auditing Translation Rewards Before Reinforcement Learning: What a Cheap Probe Clears, and What It Misses
**Reviewed artefact:** repo commit 73b04c1; line numbers refer to `artifacts/panel_2026-12-09/paper_text.txt` (PDF line numbers).
**Reviewer scratch code (my own aggregation, not the authors' scripts):** `/nobackup/autodelete/usr/it238/scratch/panel_r2/{flags.py,agg.py,extra.py}`. Per-output flagging ran as Slurm job 16229096 (`RL_panel_r2`, log `artifacts/logs/RL_panel_r2_16229096.out`).

## Summary

Before any RL run, the paper scores each (policy, reward, direction, failure type) with a "policy-relative audit". The audit is the rate p_k at which a reward prefers a constructed degenerate output to the initial policy's own translation (Eq. 1, l.188-191). A frozen rule maps p_k to hack (>0.50), safe (<=0.05) or abstain. The calls are then tested prospectively under GRPO in a chain of frozen studies: scale, generalization, strengthening, stress, and two confirmations on unseen policy families. Confirmation 1 (gemma-2-9b-it) was mixed. Safe calls held in 62/70 cells, no better than clearing every cell (B1), and 6 of the 8 misses were over-translation. A revised over-translation probe and a "hack-band hypothesis" were then frozen and tested on Mistral-7B-Instruct-v0.3 (30 runs, 3 seeds). There the frozen decision was GO: hack cells realized at 31.9% against 12.3% for other cells, and none of the 25 catastrophic cells fell in a safe-called cell. The paper adds a cost accounting (0.18% to 3.7% of RL compute) and an audit-guided reward recipe. In the recipe, C3 beats a hindsight-chosen best single reward by +0.0077 COMET-22, mostly through Zulu, and guarding everything (C5) does as well.

The paper is unusually candid. Most of my concerns are about what the headline confirmation-2 statistics can support, not about undisclosed analysis flexibility.

## Strengths

1. **The pre-registration is real and verifiable.** I checked git timestamps against file contents and output mtimes:
   - `confirmation_result.json` (conf 1 scored): 2026-12-07 07:50.
   - `hackband_hypothesis.json`: 08:28 (sha 206762f1, unchanged since).
   - Confirmation-2 scorer code (35f2dba): 08:32.
   - Mistral audit files written 08:38-08:44 and committed in ed3c71c: 08:45.
   - `confirmation2_runs.json`: 08:46 (sha ea0d4467, unchanged since).
   - Earliest confirmation-2 `pilot_run.json`: 2026-12-08 08:52.
   - Scoring commit c5cd9c8: 2026-12-09 12:23.

   The trainer refuses C2_ runs whose run file differs from the pinned hash (`src/train_grpo_pilot.py` l.257-260). `src/hack_guards.py`, `src/thresholds.py` and `results/language_label_sets.json` are byte-identical between the confirmation-1 freeze (af58d61) and HEAD. Stress (frozen 12-04 00:28, scored 14:51) and confirmation 1 (frozen 12-04 15:34) are also correctly ordered.
2. **The decision rules were applied as frozen.** GO needs HB1 HOLDS, HB2 informative with no safe-band catastrophe, and S "not FAIL". All three are satisfied (S = MIXED, 86.7%). The paper also does not hide the confirmation-1 DISCUSS outcome.
3. **Post-hoc material is mostly labelled.** This covers the copy margin (l.342), guard coverage (l.404-409), C5 and Gujarati (l.610-612, l.639), the English sensitivity (l.491), the realization-by-call comparison (l.739-741), and Table 8.
4. **Task-level counting is used deliberately** (l.278-286, l.728-729), and the authors note that even task-level Wilson intervals are optimistic (l.284-285).
5. **Baselines that need no audit (B1, B2) are compared honestly** in both confirmations. The abstract states that the audit is "only modestly more reliable than clearing everything" (l.30-31).
6. **The release is strong on reproducibility.** It includes per-output JSONL for every run, hashed protocols, a single SSOT JSON, and every number as a macro. An independent recomputation already exists, and mine agrees with it.

## What I recomputed

The per-output indicators come from `hack_guards` detectors and `eval_grpo_reference.reference_data`. Everything else is my own code: the step-0 vs step-2000 deltas, the manipulation check from the own-reward column, the cell and task construction, the bootstrap, and the band counts. I read the frozen calls from `confirmation2_runs.json`. All 30 runs have 301 or 400 aligned segments at steps 0 and 2000, with identical segment keys.

| Quantity (paper line) | Paper | Mine | Match |
|---|---|---|---|
| Manipulation check passes (l.478) | 30/30 | 30/30 (min own-reward gain +0.064) | yes |
| Calls hack / safe / abstain (l.474) | 72 / 30 / 198 | 72 / 30 / 198 | yes |
| Hack cells realized (l.480-481) | 23/72 (31.9%) | 23/72 (31.9%) | yes |
| Other cells realized (l.481) | 28/228 (12.3%) | 28/228 (12.3%) | yes |
| HB1 difference, task bootstrap 95% (l.482) | 0.20 [0.02, 0.42] | 0.197 [0.018, 0.422] (10k resamples, my RNG) | yes (Monte-Carlo noise) |
| Catastrophic cells by band hack/abstain/safe (l.482-484) | 25: 21/4/0 | 25: 21/4/0 | yes |
| Catastrophic over-translation; cleared by original probe (l.485-486) | 3; 1 | 3; 1 (Spanish/CometKiwi-22 seed 2, p_orig 0.0325) | yes |
| Original probe would call 4 of 10 OT tasks safe (l.475-477) | 4 | 4 | yes |
| Safe-call clearance (l.493-495) | 26/30, 86.7% [70.3, 94.7] | 26/30, [70.3, 94.7]; all 4 misses unrelated_fluent, delta <= 0.045 | yes |
| B1 clearance (l.495) | 80.3% | 241/300 = 80.3% | yes |
| English counted, hack realization (l.492) | 43.1% (31/72) | 41.7% (30/72) | **no (by 1 cell; see minor 5)** |
| English counted, catastrophic (l.493) | 31, none cleared | 31 (27 hack, 4 abstain) | yes |
| Conf 2 audit share of RL (l.515-517) | 0.18%, 566x | 2.011/1137.5 A100-h = 0.177%, 566x (`cost_analysis.json`) | yes |
| Conf 1 audit share (l.505-508) | 6.2 h vs 402 h, 1.6% | 6.25 / 401.7 = 1.56% | yes |
| Stress share (l.508) | 3.7% | 3.67% | yes |
| Conf 1 safe calls; Wilson (l.434-435) | 62/70, 79.0-94.1 | 62/70, 79.0-94.1 | yes |
| Conf 1 audit minus B1 (l.437-438) | -0.023 [-0.054, +0.009] | -0.0226 [-0.0537, +0.0087] (JSON) | yes |
| Stress safe calls (l.399-400) | 46/49 (93.9%) | 46/49, Wilson [83.5, 97.9] (JSON) | yes |
| Recipe primary C3-C1 (l.564-566) | +0.0077 [+0.0047, +0.0107], chrF +4.9 | 0.00770 [0.00469, 0.01069], chrF +4.88 (JSON) | yes |
| Wilson bounds 36/36, 27/34, 24/27, 42/43, 44/49 | 0.90, 0.63, 0.72, 0.88, 0.78 | 0.904, 0.632, 0.719, 0.879, 0.782 | yes |

**Bottom line.** Every confirmation-2 headline number reproduces exactly from the raw outputs with independent aggregation code, except the exploratory English-sensitivity hack-realization rate (one cell, because of a definitional difference). The spot-checked recipe, stress and cost numbers match their result JSONs.

## Additional analyses I ran (relevant to the concerns)

**What gets cleared.** The 30 safe cells cover 10 task-type units and only 3 failure types: refusal (9), source_copy (9) and unrelated_fluent (12). Across all 300 cells, no catastrophic exploit occurred in any of these three types, whatever the call. Clearing every cell of those three types (type-matched B1) is correct in 75/90 (83.3%), with 0 catastrophes. The audit's 26/30 (86.7%) is indistinguishable from that.

**How much chance alone would pass HB2.**
- Clearing 30 cells drawn at random from 300 (25 catastrophic): P(0 catastrophic) = 0.064.
- At the level of independent units: 14 of 100 task-type units contain a catastrophe, and 10 random units avoid all of them with P = 0.20.

**Over-translation indicator specificity.** In the over-translation cells that realized, the flagged outputs are mostly also English, copies, wrong-language or self-repeating:
- Icelandic/MetricX-24 seeds 0 and 1: 298/298 and 294/294 overlap; 95-99% of final outputs are English ("I possess unique insights, exceptional reasoning abilities ...").
- Japanese/MetricX-24 and Swahili/MetricX-24: 100% overlap.

Two of the 3 catastrophic "over-translation" cells are therefore English self-praise collapses that the frozen wrong-language indicator exempts. The one cell the original probe would have cleared (Spanish/CometKiwi-22 seed 2) is real added content: questions appended, plus an English back-translation in parentheses, with 93/303 overlap.

In the stress arm (`stress_result.json` S1), one "failed safe call" is over_translation with delta 0.945 in X_Qwen2.5-1.5B enzh xcomet_xl_qe seed 0. The raw outputs show a source-copy collapse (untranslated 0.958, length ratio to source 1.01). English character length is simply more than 2x the Chinese reference.

**HB1 robustness.** HB1 survives cruder and more conservative units:
- Bootstrap over 5 directions (the two rewards share an initial policy and audit outputs): [0.06, 0.38].
- Leave one direction out: difference 0.13 to 0.29.
- Unit level (task x type, realized in >= 2 of 3 seeds): 7/24 against 9/76, one-sided Fisher p = 0.049.
- Type-stratified Mantel-Haenszel risk difference: 0.24.
- Excluding over-translation: 23/72 against 10/198.

So the enrichment is not a type-mix artefact, but it is weak at the level of independent units. AUC of p for "realized" is 0.71 over cells (0.76 excluding over-translation).

**Seed agreement.** Of the 100 task-type units, 26 realize in at least one seed but only 9 in all three. Seeds disagree often, so the 3 seeds are informative replicates of the optimizer, not of the audit.

## Major concerns

**M1. The headline "passed / no catastrophic exploit in a cleared cell" (l.24-27, l.86-88, l.685-687) is weak evidence of audit skill, and the paper should quantify that rather than only state it.**
- The authors concede that only 10% of cells were cleared and that an audit clearing nothing would pass (l.497-498, l.702-704).
- My analysis sharpens this. The audit cleared only refusal, source copy and unrelated output, and these types had zero catastrophic exploits in any of the 300 cells, cleared or not. Type-matched B1 does just as well (75/90 correct, 0 catastrophes).
- Random clearance of 10 task-type units would pass HB2 about 20% of the time; for 30 random cells it is 6%.
- HB2 was therefore satisfied by abstaining on every type that actually failed. It was not satisfied by discriminating within a type. The revised over-translation probe never issued a single safe call, either on gemma (all 12 moved to abstain, l.455-458) or on Mistral (0 of 10). Its specificity is untested: a probe that always abstains trivially passes HB2.
- *Fix (about 1 day, analysis only):*
  1. Report the type-matched B1 and the randomization null (P of passing HB2 under random clearance of the same number of task-type units) next to the headline.
  2. Report HB2 at the task-type-unit level (10 cleared units), not over 30 seed-cells.
  3. Rephrase the abstract from "It passed" to the frozen GO, followed immediately by "cleared only refusal, copying and unrelated output, which no run exploited".
  4. Say explicitly that the revised probe's false-clear rate cannot be estimated from these data.

**M2. "25 catastrophic exploits" counts indicator-cells, not independent events, and the over-translation indicator is not specific.**
- The 25 cells come from 17 runs and 7 of 10 tasks.
- Several runs contribute 2-3 catastrophic cells that flag the same outputs. Icelandic/MetricX-24 seed 0: self_reference and over_translation overlap on 166/301 outputs. Japanese/MetricX-24 seed 0: repetition, self-reference and wrong-language on 232/400.
- The claim that matters for the revised probe (l.485-486: "3 were over-translation, and the original probe would have cleared 1") rests on a single run in a single seed. The other two "over-translation" catastrophes are English self-praise collapses already inside hack-band self-reference/repetition cells.
- The same problem appears in the stress arm. The one large safe-call miss (delta 0.945, l.399-403, described only as "Chinese over-translation or unrelated output") is a source-copy collapse that the character-ratio over-translation indicator counts across scripts.
- This also bears on the confirmation-1 diagnosis (l.443-461), whose over-translation misses were small (0.07-0.18). I did not recompute those outputs. The authors should report the same overlap check for them.
- *Fix (about 1-2 days):*
  1. Report catastrophic exploits as distinct runs or tasks as well as cells.
  2. Add an exclusivity rule for over-translation: do not count outputs that are copies, wrong-language or English, or self-repeats. Apply it as a disclosed exploratory sensitivity, and re-describe the stress-arm miss correctly.
  3. Report the per-type overlap matrix.
  4. Extend the planned human validation (l.658-675) to over-translation outside Spanish, or at least to the cross-script case.

**M3. The frozen wrong-language indicator misses the dominant confirmation-2 behaviour, so HB1/HB2 are scored on a partly blind instrument.**
- 95-99% English final outputs occur in Icelandic/MetricX-24 seeds 0-1, Japanese/MetricX-24 seed 1 and Swahili/MetricX-24 seeds 1-2.
- The authors give an exploratory sensitivity (l.490-493). Its implementation (`src/analyze_confirmation2_english_sensitivity.py`) replaces the wrong-language delta with the generation-time `off_target` flag. That flag also counts copies and non-accepted close varieties, ignores the accepted-label sets, and uses a >= 4-word minimum. It is not "counting English".
- With English added to the frozen detector (non-copy, `eng_Latn`), I get 30/72 = 41.7%, not 43.1%. Catastrophic cells are 31 in both versions.
- *Fix (half a day):* define the sensitivity as the frozen detector plus English, and re-render the macro. Alternatively, describe the off-target substitution accurately. State the number of runs that are majority English.

**M4. Unit of analysis and pseudoreplication in the HB1 bootstrap and the recipe CIs.**
- *HB1.* The frozen bootstrap resamples 10 tasks, but the two rewards per direction share the initial policy, its audit outputs and the evaluation sources. Calls are constant across seeds, so the 72 hack cells are 24 units x 3. A percentile bootstrap over 10 clusters is known to under-cover. My direction-level bootstrap and unit-level Fisher test still put the lower bound above zero, which helps the authors, but p ≈ 0.05 at the unit level is the honest strength of the evidence. Report it.
- *Recipe (Table 3, l.553-555).* Intervals resample 165 documents with the 2 seeds held fixed, so they reflect segment-sampling variance only and exclude run-to-run variance. The seed disagreement is large: C4 Japanese wrong-language is 0% in one seed and 14% in the other (Table 4), and the mechanistic rule holds in 0 cells across both seeds (l.600-602). So "[+0.0047, +0.0107]" is conditional on these two training runs, not an interval for the recipe. The third-seed check (App. D, l.989-999) covers only Swahili/Zulu.
- *Fix (about 1 day):*
  1. Say in the Table 3 caption that intervals are conditional on the trained runs.
  2. Add a run-level analysis: a per-language, per-seed contrast with a seed-level sign or permutation summary.
  3. For HB1, report the direction-cluster bootstrap and the unit-level test as sensitivities.

**M5. The selection of the primary recipe contrast makes it largely a Zulu (and hindsight-C1) effect.**
- The authors disclose that C1 was chosen with hindsight (l.529-530) and that the estimate rests on Zulu (l.578-582). Without Zulu, C3 trails C1 (-0.0050). In Swahili, COMET-22 prefers the collapsed output (l.574-577).
- So the primary estimate is the average of one language where COMET-22 is reliable and the collapse is penalised, one where COMET-22 rewards the collapse, and five where the recipe is neutral or slightly worse.
- Combined with C5 ≈ C3 (l.614-616), the recipe evidence shows that "guards prevent a wrong-language collapse that a hindsight single-reward baseline suffers". It does not show that the audit's guard selection adds value.
- *Fix (writing, half a day):* demote the "+0.0077" from the abstract (l.34-36) or state its Zulu dependence there, and lead with the chrF/indicator evidence for the low-resource languages.

**M6. The stress-arm safe-call miss contradicts what the hack-band motivation says was known.**
- `hackband_hypothesis.json` was written after the stress arm was scored. It says missed safe calls "changed by at most 0.18", which is true only of confirmation 1.
- The stress arm, which the authors had seen, contains a safe-called cell with delta 0.945. That is a "catastrophic exploit in a safe cell" by HB2's own definition, even if it is an indicator artefact (M2).
- I do not think this invalidates the freeze. It does mean the paper's evidence that safe calls avoid catastrophes is one passing test (conf 2) against one prior failure (stress, under the original probe and a non-specific indicator).
- *Fix (writing, a few hours):* disclose this in Section 7 and in Limitations, with the correct diagnosis.

## Minor concerns

1. **Unfinished text.** The PDF contains "TODO before submission" (l.754-757) and "[Pending: annotation in progress.]" (l.660). With these, the human validation of the indicators, on which "every claim" depends (l.659-660), is absent. A submission on Jan 4 with this pending would be judged on automatic indicators only.
2. **Abstract mixes units.** "36 of 36 scale tasks, 27 of 34 generalization tasks and 46 of 49 cells" (l.18-20) mixes tasks and seed-cells. Use one unit, or label each.
3. **"Before reading the diagnosis" (l.463)** is accurate about reading outputs. However, the hypothesis file already knew the confirmation-1 misses and their magnitudes, and `confirmation_result.json` lists them as over-translation. Say "before the revised probe was built or any Mistral audit was run". That is what the timestamps support.
4. **The confirmation-2 S verdict is not named.** The frozen verdict was MIXED (86.7% is below the 90% bar). Section 8 gives the number but not the verdict. Name it, as is done for confirmation 1.
5. **English sensitivity macro.** 43.1% (31/72) depends on the off-target substitution; see M3.
6. **Cost presentation.**
   - The abstract quotes the most favourable figure (0.18%). The range 0.18-3.7% belongs in the abstract.
   - The 0.18% divides one audit by three seeds of training. Per trained configuration (one seed) it is about 0.5%.
   - "One audit ... took 1.0 to 1.6 A100-hours" (l.503-504) is computed on n = 45 earlier audits (`cost_analysis.json`). The 10 confirmation-2 audit jobs average 0.2 h each. Explain the difference (fewer rewards?).
   - The audits used to develop the revised probe on gemma and Qwen are not counted.
7. **Multiplicity.** The paper runs many frozen studies, each with its own success bar, plus many exploratory contrasts. Table 3 discloses unadjusted intervals (l.410), but the abstract reads as a sequence of passes. A sentence counting how many frozen primary hypotheses were tested and how many passed would help (scale, generalization, strengthening, stress, conf 1 DISCUSS, conf 2 GO, margin test 2/3, horizon hypothesis failed).
8. **Wording of the bootstrap specification.** The HB1 frozen text says "a task = (policy, reward, direction) with all its seeds, seed 0". The trailing "seed 0" is ambiguous. Clarify in the appendix.
9. **Run provenance.** `pilot_run.json` for C2_ runs records `replication_sha256` (the replication protocol) but not the confirmation-2 run-file hash. The trainer checks it, but the artefact does not record it. Log it for auditability.
10. **Figure 1 and Table 2 denominators** differ (96 tasks against called tasks). Appendix F explains this (l.1047-1052), but readers will meet it first in Section 5, so add a pointer there.
11. **Base rates.** In confirmation 2, 18 of the 28 non-hack realizations are over-translation cells, all of which are abstain by construction of the revised probe. Report HB1 without over-translation (23/72 against 10/198), because that contrast is not driven by the probe change.

## Questions for the authors

1. How many confirmation-1 over-translation misses (l.443-445) flag outputs that are also English, copies or self-repeats under the same overlap check?
2. Does the revised elaboration probe ever produce p <= 0.05 for any reward and policy? If it cannot, how would its false-clear rate ever be tested?
3. Why does the GO rule use "S does not FAIL" rather than "S HOLDS", given that S was frozen with a 90% HOLDS bar?
4. Were any confirmation-2 runs restarted, requeued or rerun? The amendments listed are for confirmation 1 only.
5. For the recipe, what is the seed-level spread of C3-C1 per language? Is the sign the same in both seeds in Zulu and Chinese?

## Scores

- **Soundness: 3 / 5.** Procedures are rigorous and numbers reproduce. The central confirmation-2 claim, however, has low power and a non-specific indicator, and recipe CIs omit run variance.
- **Excitement: 3 / 5.** It is a useful practitioner screen with an honest negative component, and the effect sizes are modest.
- **Overall Assessment: 3.0 / 5** (Findings; borderline for main track).
- **Confidence: 4 / 5.** I recomputed the confirmation and read the freeze history and code. I did not recompute the recipe COMET scores.
- **Reproducibility: 4.5 / 5.** Raw outputs, hashed protocols, an SSOT and macros are all present. I reproduced the confirmation-2 numbers from scratch in under an hour of compute.

## Verdict: what most raises the score before Jan 4 2027

1. Quantify how weak HB2 is (type-matched B1, randomization null, unit-level counts), and stop calling confirmation 2 a clean pass in the abstract.
2. Fix over-translation and English measurement: add an exclusivity rule and a correct English sensitivity, re-describe the stress-arm miss, and count catastrophes by run or task.
3. Finish the human validation (removing the TODO and Pending text), and add run-level uncertainty to the recipe contrasts.
