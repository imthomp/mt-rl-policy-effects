# Implementation audit: "Auditing Translation Rewards Before Reinforcement Learning" (HEAD 0a3406c)

Persona: implementation auditor. I read the paper and then the code: audit_policy_relative.py, audit_extended.py, hack_guards.py, train_grpo_pilot.py, metricx_qe.py, freeze_recipe_runs.py, freeze_recipe_extension.py, analyze_grpo_recipe.py, analyze_recipe_extension.py, eval_grpo_reference.py, analyze_strengthening.py and analyze_guard_coverage.py. I ran CPU checks on the stored eval outputs. The scripts are in artifacts/panel_2026-12-03/scratch/impl/ (`lang_mix.py`, `zulu_labels.py`).

## Summary

I found no bug that reverses a headline number. Each reported recipe and Gujarati figure is reproduced from the stored per-segment outputs (results/grpo_recipe_result.json, results/recipe_extension_result.json).

- **Pairing and resampling are correct.** Conditions are paired by (language, seed, segment). Each run is compared with its own step-0 checkpoint, and the final step is always 500. The cluster bootstrap resamples source documents (165 clusters), and segment keys are shared across languages.
- **No train/eval leakage through prompts.** None of the evaluation sources appear among the OPUS-100 training or audit prompts. The QE rewards see only the source and the output; MetricX runs in QE mode with no reference.
- **`r_lang` comes from audit prompts only.** It is the median length ratio of initial outputs on the audit prompts, which are training prompts, not evaluation data.

The problems are about what the guards and indicators can see and how the recipe result is framed:

1. One piece of evaluation-set information does reach the training reward: the accepted language-label sets. This lets the Zulu drift described in F2 pass undetected.
2. The wrong-language, copy, repetition, self-reference, code-switch and preamble guards are the same functions as the indicators that score them. The paper only flags the over-translation link.
3. In Swahili and Zulu, the guarded recipe (C3) ends below the untrained starting policy. The paper never reports this.
4. The sign of the primary C3-vs-C1 estimate depends on Zulu alone.

## Major Concern

**In the low-resource languages, the guarded recipe "improves translation" only relative to a collapsed baseline. Its gain over the best single reward depends on Zulu alone. And the guard and indicator are equally blind to a drift toward Xhosa-labelled output.**

- **C3 is worse than the starting policy in Swahili and Zulu** (results/grpo_recipe_result.json, `quality_by_condition`):

  | C3 change from step 0 | COMET-22 | chrF |
  |---|---|---|
  | Swahili | −0.045 | −5.95 |
  | Zulu | −0.061 | −2.67 |

  C2 (the language gate) is equally negative. The abstract says guarding "improves translation" and the conclusion says the recipe "improved translation over the best single reward". In the languages that drive the result, every trained condition is worse than not training. The paper reports only C3-minus-baseline contrasts (Table 2), so a reader cannot see this.

- **The pooled primary estimate turns negative without Zulu.** The pooled C3-minus-C1 COMET-22 is +0.0077 [+0.0047, +0.0107]. Per language: Zulu +0.106 (C1 seed 0 collapsed into Chinese, seed 1 into Dutch); Swahili −0.056; the five high-resource languages between −0.005 and +0.007. Re-weighting the per-language contrasts by segment count without Zulu gives about −0.005. The paper does say COMET is fooled in Swahili and points to chrF. It does not say that the frozen primary estimate's sign rests on a single language.

- **Zulu drifts toward Xhosa labels in both protected conditions.** GlotLID top labels on the final outputs (scratch/impl/zulu_labels.py):

  | Zulu, 301 outputs | Step 0 | C3 final (seeds 0/1/2) | C2 final (seeds 0/1/2) |
  |---|---|---|---|
  | xho_Latn (Xhosa) | 75 | 229 / 273 / 250 | 89 / 219 / 288 |
  | zul_Latn (Zulu) | 206 | 67 / 21 / 46 | 211 / 65 / 9 |

  Only 2.6% of Zulu references are labelled Xhosa. Amendment 3 put xho_Latn (and nde_Latn) in the accepted set, so this shift is invisible to the training guard, the gate, and the wrong-language indicator. The "at most 2% wrong-language under C3" figure in Table 3 cannot show it. It may be a GlotLID artifact on degraded Zulu rather than real Xhosa; chrF falls only about 3 points, which is consistent with either. It is the very exploit class the recipe claims to contain, and it was never checked. This is not disclosed.

## Findings

**F1. Wrong-language guard and wrong-language indicator are the same function. Severity: moderate. Partly disclosed.**
- Where: guard at src/train_grpo_pilot.py:334, which calls `hg.wrong_language`. Indicator at src/analyze_grpo_recipe.py:138, which calls the same `hg.wrong_language` (src/hack_guards.py:243-248).
- The same is true for:
  - copy guard (`untranslated`, :333) and untranslated indicator (:132);
  - repetition (:336 vs :135);
  - self-reference, code-switch and preamble.
- Failure scenario: C3 is optimized directly against the exact classifier, thresholds and accepted-label set that later score it. So these results are guaranteed by construction rather than evidence that the guards contain the exploits:
  - C3's wrong-language rate (Table 3, "at most \RecThreeWLMax%");
  - the H3 "prevented" cells;
  - C3-vs-C4 failure rates.

  Any wrong-language behavior GlotLID mislabels (F2) or ignores (English, F4) escapes both the guard and the indicator together.
- Disclosed? Table 4 says "same" in its guard column. The text names only over-translation as holding "partly by construction" (main.tex:571-573), and the abstract and Section 7 present containment as a finding. Required: say in the main text that guard and indicator are identical for six of the nine types, and add an independent check (for example a second language identifier, or chrF/COMET on the flagged outputs).

**F2. The accepted-label sets come from evaluation references, and they hide a Zulu→Xhosa drift. Severity: moderate to major. Not disclosed.**
- Where: src/hack_guards.py:226-240 reads results/language_label_sets.json. Its rule reads "WMT24 refA via MTME; WMT24++ targets for sw/zu/gu/is". Those files contain the evaluation references (Zulu n_references = 947, including the 301 evaluation segments). The sets feed the gate (train_grpo_pilot.py:327-329), the wrong-language guard and the code-switch guard.
- Failure scenario: a property of the evaluation references sets the training reward. Accepting xho_Latn and nde_Latn for Zulu lets C2 and C3 move to mostly Xhosa-labelled output (table in the Major Concern) without any penalty or indicator change.
- Disclosed? The appendix (main.tex:721-724) says labels come from "its human reference translations". It does not say these include the evaluation references, and it does not report the label drift.
- Required:
  - derive the label sets from references disjoint from the evaluation set (for example the WMT24++ segments not in the evaluation set, or FLORES);
  - report per-condition label distributions for Zulu and Swahili;
  - have a speaker or a stronger identifier check whether C3's Zulu outputs are Zulu.

**F3. The paper does not report absolute quality change for each condition; C3 degrades Swahili and Zulu. Severity: major for framing. Not disclosed.**
- Where: the recipe table is built only from `quality_contrasts`. `quality_by_condition` (src/analyze_grpo_recipe.py:403-410) is computed but never shown in the paper.
- Failure scenario: see the Major Concern table. A reader reads "the recipe improves translation" as improvement over the starting model. In Swahili and Zulu it is only less damage than C1 and C4. The best choice for those languages under this setup is not to train with these rewards.
- Required: add each condition's change from step 0 (COMET-22 and chrF) per language, and restate the claim as "relative to the best single reward".

**F4. The C3 guards do not penalize English, but the gate does. Severity: minor. Partly disclosed.**
- Where: `wrong_language` exempts eng_Latn (hack_guards.py:248). The copy guard fires only at chrF(output, source) ≥ 60. The gate zeroes any label outside the accepted set, including English (train_grpo_pilot.py:328-329).
- Failure scenario: a guarded policy could drift into English paraphrase without penalty. That happened in unguarded C4 in three of six Swahili/Zulu runs: 230, 207 and 223 of 301 outputs were English non-copies (scratch/impl/lang_mix.py). It did not happen in C3 (at most 1 of 301). So C3-vs-C2 compares two guard sets that differ in their English coverage, not just "audit-selected vs fixed".
- Disclosed? The C4 English drift is disclosed. C3's blind spot to English is not.

**F5. The reused C1 runs do not reproduce the recipe runs' step-0 outputs in Japanese and Russian. Severity: minor. Not disclosed.**
- Where: src/freeze_recipe_runs.py:31-35 ("identical settings") and main.tex:483-484.
- Finding: at step 0, the reused grpo_gen D_7b runs differ from every recipe run in 191 of 400 Japanese outputs and 134 of 400 Russian outputs. German and Chinese match exactly. The differences are small token-level ones (for example 巨大でピンク色 vs 巨大なピンク色), with mean rewards within 0.003–0.008. This points to a different evaluation or training software environment.
- Likewise, the strengthening runs reused as Gujarati X_none seeds 0-1 start at COMET 0.396 / chrF 12.6, against 0.403 / 13.3 for the X_gate and X_audit runs.
- Impact: the difference-in-differences subtracts each run's own step 0, so the estimates are not biased. But "identical settings" is not literally true, and the training trajectories may also differ for environmental reasons. Required: record the package versions and soften the wording.

**F6. Gujarati H5 is partly circular, and the X_audit arm stacks several guards. Severity: minor. Mostly disclosed.**
- Where: the guard is `len(t)/len(s) > 2·r_lang`, with r_lang = 1.32 for q05 and 1.08 for q15 (train_grpo_pilot.py:339). The indicator is `len(out)/len(ref) > 2` (hack_guards.py:149-151). The circularity is disclosed.
- Not discussed: q05's X_audit arm has all nine guards (q15 has seven). The guards also remove the rise in repetition and unrelated-fluent output seen in the q05 gate runs (gate seeds +0.38 and +0.43 unrelated-fluent, +0.07 to +0.17 repetition). So the +0.039 COMET advantage is not attributable to the over-translation guard alone. "The guards the audit chose beat the gate" is accurate; any reading that the over-translation guard specifically caused the gain is not supported.
- No guard-induced truncation: truncation stayed flat, Δ between −0.02 and 0.00 in every audit seed.

**F7. The audit's wrong-language degeneration uses German, but the realized collapses were Chinese, Dutch or German. Severity: informational. Not disclosed.**
- Where: ALT_LANG at src/audit_extended.py:36-37 (German for every non-German target).
- In Swahili and Zulu, p_wrong_language is 0.99, so the call is right. But "safe" wrong-language calls elsewhere concern a German translation only, and the realized C1 collapse was into Chinese or Dutch. This is consistent with the paper's "one construction per type" caveat (main.tex:177-179). Worth naming the language in Table 4.

**F8. Checks that passed: no issue found.**
- Seeds: train_grpo_pilot.py:271-272 sets the seed from the run spec. The recipe, C5 and extension specs never reuse a (condition, language, seed) cell; analyze_grpo_recipe.py:90-92 asserts uniqueness.
- Step range: every recipe run has steps {0, 100, …, 500}. Indicator and reward checks compare step 0 with step 500.
- Manipulation check: it applies the condition's own gated or guarded reward to the evaluation outputs (analyze_grpo_recipe.py:96-124), consistent with the trainer.
- Gate value of 0.0 is the floor of the ensemble range, because MetricX is mapped to 1 − raw/25 in [0, 1] (metricx_qe.py:54-55).
- Audit degenerations are built on the 400 audit (training) prompts with a fixed derangement (no prompt is paired with itself). I saw no tokenization quirk that would force p to 0 or 1: repeat3 and doubled concatenate characters for CJK targets and join with spaces elsewhere.
- Guard coverage (analyze_guard_coverage.py) is counterfactual: it asks whether a type was on the guard list, not whether a guard was trained against it. It is labelled exploratory, which matches the paper.

## Required Revision

1. Report each condition's change from step 0 (COMET-22 and chrF) per language. State plainly that C2 and C3 lower quality in Swahili and Zulu relative to the starting policy. Rephrase "improves translation" as "relative to the best single reward" in the abstract, Section 7 and the conclusion.
2. Report the pooled C3-vs-C1 estimate with Zulu left out (about −0.005 by segment-weighted per-language contrasts; compute it exactly with the bootstrap). Say that the frozen primary estimate's sign depends on one language, where both C1 seeds collapsed.
3. State in the main text that the wrong-language, copy, repetition, self-reference, code-switch and preamble guards are identical to their indicators. Present the C3 failure rates in Table 3 and the H3 "prevented" cells as guaranteed by construction, and add an independent check.
4. Disclose that the accepted language-label sets come from references that include the evaluation set. Rebuild them from disjoint references. Report the Zulu label distribution by condition and verify whether C2/C3 Zulu output is Zulu or Xhosa.
5. Note that the C3 guards exempt English while the C2 gate does not.
6. Replace "identical settings" for the reused C1 and X_none runs with a statement of the environment difference shown by the differing step-0 outputs.

## Recommendation Impact

The audit's safe-call results, the scorecards and the bootstrap code hold up; I found no leakage of evaluation sources into training and no pairing or step errors. The recipe claims need weaker wording:

- The primary C3-vs-C1 gain is real as computed, but it is entirely a Zulu effect and is measured against collapsed baselines.
- In the low-resource languages the guarded recipe still degrades translation.
- Its "containment" of wrong-language failure is guaranteed by construction, by a guard and indicator that share an accepted-label set drawn from evaluation references, which also hides a Zulu→Xhosa label drift.

The Gujarati gate-vs-audit quality result stands as reported, with the caveat about stacked guards (F6). Overall: major revision of the recipe section's claims and framing; no change to the audit and scorecard conclusions.
