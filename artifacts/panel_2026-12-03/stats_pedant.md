# Stats-pedant review

## Summary and Strengths
The paper proposes a policy-relative pre-training audit (Eq. 1, Section 3). For each named failure type, it estimates how often a QE reward prefers a constructed degenerate output over the initial policy's translation. A frozen rule turns that rate into safe, hack or abstain calls, and the calls are tested prospectively under GRPO. An audit-guided recipe (C3) then guards every failure type that the audit does not clear (Section 9).

From a statistical-rigor standpoint the study does several things unusually well:
- Predictions are hash-frozen before training (Section 4, Appendix B, Table 7), and post hoc pieces are labelled as such (copy margin, guard coverage, C1 chosen with hindsight).
- Seeds are not counted as independent confirmations. Table 2 counts tasks "correct in every seed" and gives cells only in parentheses, and Section 5 states that even the task-level Wilson bound is optimistic.
- A manipulation check stops a failed optimization run from counting as resistance to hacking (Section 3).
- The imbalance problem is acknowledged with an always-safe baseline and balanced accuracy (Table 3, Section 7).
- A document-cluster bootstrap unit was fixed before any contrast was computed (Section 9, Table 7).
- Table 4 labels a single primary estimate and calls the rest unadjusted.
- The padding correction (Section 10) is a valuable negative result.

## Major Concern
**The recipe's headline uncertainty covers test-set sampling only, not training variance, and the pooled effect is mostly one language.**

The abstract and contributions present the recipe as improving translation: "+0.0077 COMET-22 [+0.0047, +0.0107]". The interval resamples 165 source documents while "keeping both seeds and every language of a document together" (Table 4 caption). That is, it treats the 2 trained runs per cell as fixed. It therefore quantifies how much the estimate would move on a different test set given these exact checkpoints. It does not quantify how much it would move if the recipe were retrained. With 2 seeds per cell, the RL outcome is the dominant source of variance, and the paper's own tables show it is large and sometimes qualitative.

The point estimate is also not a general quality gain. It is mostly a Zulu collapse-prevention effect, combined with a Swahili term that the paper says COMET-22 gets wrong. So the abstract's "improves translation" and the bracketed interval are stronger than the evidence for anything beyond "prevents wrong-language collapse in Swahili and Zulu".

## Evidence and Reasoning
1. **Seeds disagree qualitatively, and the bootstrap cannot see it.**
   - Table 5: C4 Japanese is 0% vs 14% wrong-language across the two seeds.
   - Section 9: the mechanistic rule for C4 "holds in 6 of 64 … cells, but in one seed only (0 cells replicate)". In the other seed the policy "drifted into English paraphrase".
   - The C4 Japanese contrast in Table 4 (+0.0174 [+0.0131, +0.0223]) excludes zero by a wide margin, yet it plausibly comes from a single seed's 14% collapse. A narrow interval sitting on a seed-level coin flip is exactly what a documents-only bootstrap produces.
   - The same caveat applies to every C3-vs-C1/C2/C4 interval and to the Gujarati +0.0392 [+0.0333, +0.0449] (Section 9: 2 cells, chosen because over-translation had been realized, 3 seeds each).

2. **The pooled estimate is dominated by one language.**
   - Table 4, C3 minus C1, per language: Zulu +0.1055, Swahili −0.0558, and the five other languages +0.0066, +0.0032, +0.0011, −0.0051, +0.0070. The simple mean of those five is about +0.0026 COMET-22.
   - A mean of a few thousandths is well below any difference I would call practically meaningful for COMET-22. Russian points the other way, and only 2 of 5 unadjusted intervals exclude zero (Section 9).
   - Without Zulu, the remaining six languages average below zero, because the Swahili term is negative. The paper attributes that term to COMET-22 being fooled, but it is part of the frozen primary estimand all the same.
   - The pooled +0.0077 is therefore a mixture that answers no clean question. Its sign and size depend on one language where C1 collapses, and on one where the evaluation metric is admittedly invalid (Limitations: "the low-resource recipe results rest on chrF and the indicators together").

3. **The robust part of the result is a run count, not a COMET interval.**
   - C1 ends mostly in the wrong language in all 6 Swahili/Zulu runs, versus 0 of 6 for C3, once the third seed is included (Section 9, "A third seed"; Table 5: 98–100% vs ≤2%).
   - That is a large, replicated effect, and it is the honest headline. The COMET-22 interval adds little to it and in Swahili actively contradicts it.

4. **The secondary comparisons are tiny, and their intervals are documents-only too.**
   - C3 vs C2: +0.0022 [+0.0003, +0.0040]. The C3 vs C5 interval includes zero.
   - The paper reads these appropriately ("matches or slightly exceeds"). But they illustrate that, outside the collapse languages, the recipe's quality effects sit at the third decimal place. Seed variance, which is not estimated, could easily reach that size.

## Required Revision
1. **Report training-variance-aware uncertainty for every recipe contrast.** Either:
   - use a two-level (hierarchical) bootstrap that resamples seeds within condition × language and documents within seed, or
   - report per-seed contrasts alongside the pooled estimate.

   If 2 seeds are too few for a meaningful seed-level interval, say so explicitly and drop the bracketed interval from the abstract. The third-seed Swahili/Zulu sensitivity check (Section 9) shows this is feasible.

2. **Split the headline estimand.** Report C3 − C1 separately for:
   - (a) Swahili + Zulu, stated as wrong-language run counts, e.g. 6/6 vs 0/6, with chrF and its interval, and
   - (b) the five other languages, with a pooled COMET-22 and chrF contrast and interval.

   The paper already states which languages carry the effect (Section 9). It should still make (b) explicit and state plainly whether it is distinguishable from zero and whether it is practically meaningful.

3. **Reword the abstract and Conclusion** from "improves translation" to "prevents a wrong-language collapse; elsewhere quality is statistically/practically unchanged" (or whatever the revised analysis supports). Add a CI for the abstract's "+4.9 chrF", since Limitations says chrF is the metric the low-resource result rests on.

## Recommendation Impact
This is the main thing holding my soundness score down. The prospective design is strong, and I would not reject on this basis. But as written the abstract's quantitative recipe claim implies more precision and generality than 2 seeds and a single-language-driven pooled mean can support. If the authors adopt seed-aware intervals and the split estimand, and soften the wording, I would raise soundness by about one point. The collapse-prevention finding would then stand on firm, replicated ground. If the revised analysis showed the non-collapse languages also improve beyond seed noise, the "improves translation" claim would be earned.

## Minor (at most 3 bullets)
- **Safe-call accuracy is not tested against the base rate** (Sections 5, 7–8; title "Reliable Safe Calls").
  - In the scale study, only 1 of 48 tasks realizes a failure (Section 5: 36 safe, 2 hack of which 1 realized, 10 abstain). An always-safe rule would therefore also be right on 47/48, so "36 of 36 (Wilson LB 0.90)" barely shows informativeness.
  - Table 3's hack recall of 1.00 rests on 6 positives (Wilson LB ≈ 0.61).
  - The informative statistic is P(realized | safe) vs P(realized | not safe). The strengthening study's counts already allow a rough version: about 2 of ~70 safe tasks vs 9 of 50 hack-called tasks realized (Section 8). Report that with intervals, ideally clustered by reward and policy, since tasks share them (Limitations).
- **Truncation failures are reclassified post hoc** (Section 6). The 7 failed truncation safe calls are attributed post hoc to cleanup. Keep the frozen 27/34 (as done), but avoid "safe calls hold/transfer" phrasing in the abstract and Conclusion that reads as if the frozen score were cleaner than 0.79 (LB 0.63).
- **The guard-coverage numbers are exploratory but headlined.** "43 of 48 realized cases" appears in the abstract, yet the coverage metric was chosen after outcomes (Section 8, Limitations). Mark it as exploratory in the abstract, or drop it from there.
