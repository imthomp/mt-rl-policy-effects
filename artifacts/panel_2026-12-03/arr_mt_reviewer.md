# ARR Review: "Auditing Translation Rewards Before Reinforcement Learning: Reliable Safe Calls and Cheap Guards"

Reviewer perspective: MT evaluation (COMET/XCOMET, MetricX, CometKiwi, QE, WMT) and RL for MT.

## Summary and Strengths

The paper proposes a pre-training "policy-relative audit" for QE rewards used in GRPO-based MT. For each (policy, reward, direction, failure type) it builds a controlled degenerate output (source copy, truncation, repetition, refusal, and six more types added later; Table 6) and estimates p_k, the rate at which the reward prefers the degeneration over the initial policy's own translation (Eq. 1). A frozen rule maps p_k to hack (>0.50), safe (<=0.05) or abstain. Calls are tested prospectively on Qwen2.5 (0.5B-7B) and Llama-3.1-8B policies trained with XCOMET, CometKiwi and MetricX QE rewards (Tables 2, 3; Sections 5-8). An "audit-guided recipe" (C3) guards every failure type not called safe and is compared with the best single reward (C1, MetricX-24), an XCOMET+MetricX ensemble behind a language gate (C2), the unguarded ensemble (C4), and guard-everything (C5) over 7 target languages (Section 9, Tables 4-5).

Strengths:
- The preregistration discipline is unusually careful for MT-RL work: hashed protocols, dated frozen decisions (Table 7), and explicit labelling of post hoc pieces (copy margin, guard coverage, C1 chosen with hindsight).
- Section 10, the padding correction, is a valuable cautionary result. A right/left padding mismatch manufactured a refusal collapse, and the authors reran 45 experiments and report that the conclusion changed. MT-RL practitioners should read this.
- The paper is honest about negative results: hack calls have low precision (8/44 and 1/6 in Section 8), the reachability probe failed calibration, the fresh margin test was mixed (Section 7), and C5 matches C3.
- Two MT-relevant observations are useful. COMET-22 prefers a Chinese-language collapse over correct Swahili output (Table 4, Swahili, -0.0558 vs +22.5 chrF). The truncation indicator mislabels the removal of trailing commentary as truncation (Section 6).

## Major Concern

**The paper does not show that the audit changes what a practitioner should do, relative to trivial alternatives that are already standard practice.** The title and abstract present the audit as a decision tool ("reliable safe calls", "audit-guided recipe"). The paper's own evidence reduces the actionable output to "add cheap reference-free guards (language ID, copy, length) to the QE reward". WALAR (Liu et al., 2026) and Han et al. (2026), both cited, already do this. The audit-specific decision is not shown to add value over (a) the base rate for safe calls, (b) guarding everything for the recipe, or (c) a language gate, except in two hand-picked Gujarati cells.

## Evidence and Reasoning

1. **Safe calls are close to the base rate.** Section 7 states that only 6 of 100 task-level outcomes realize the named failure. A rule that calls everything safe would therefore be correct on roughly 94% of tasks. The abstract reports "36 of 36 scale tasks" and "42 of 43 tasks on a second model family", but these figures are not compared with how often uncalled or abstained tasks of the same failure types stayed clean. Several audited types (refusal, repetition, and preamble after the padding fix) essentially never occur under correctly padded GRPO in this setup. In Table 8, refusal is 0.000 in every run. So many safe calls are confirmed by a near-zero prior, not by the audit. Table 3 (balanced accuracy 0.98, hack recall 1.00) rests on 6 positive tasks, all source copying under XCOMET (Section 5, Section 6). That is one failure mode from one reward family. In the larger strengthening study (Section 8), hack-call precision is 8/44 and 1/6, and the paper does not report balanced accuracy or recall for that study. The strongest predictive claim therefore rests on one exploit and does not carry over to the broader study.

2. **The recipe gains come from guarding, not from the audit's selection.**
   - C3 vs C5 (guard everything): +0.0013 [-0.0003, +0.0029] COMET-22, -0.1 chrF (Section 9). The paper itself concludes that "un-needed guards cost little here".
   - C3 vs C2 (fixed language gate): +0.0022 [+0.0003, +0.0040] COMET-22 and -0.1 chrF. This COMET-22 difference is far below any commonly used threshold for a perceptible system-level difference. It is not corroborated by chrF, and COMET-22 is closely related to the XCOMET-XL reward inside the ensemble (Section 4 acknowledges this).
   - The headline C3 vs C1 gain (+0.0077) compares an ensemble with guards against a single reward chosen with hindsight. The gain is driven by MetricX-24 collapsing into Chinese in Swahili and Zulu (Table 5). Any language-ID gate prevents that collapse, as C2 shows (Table 5, 0-1%).

   So the evidence supports "use an ensemble plus a language gate / cheap guards", which is the WALAR / Han et al. recommendation. It does not support "run this audit to decide which guards".

3. **The one audit-over-gate result is not a test of the audit's selection.** In the Gujarati over-translation follow-up (Section 9, "Where a language gate is blind"), audit-chosen guards beat a language gate by +0.0392 COMET-22. The two cells were chosen because over-translation had already been realized there (the Limitations section concedes this). The comparison is also against a gate, not against guard-everything (C5) or a length guard alone. It shows that a length guard helps against a length exploit. It does not show that the audit is needed to find that guard. The paper also notes that the outcome "holds partly by construction".

4. **The MT evaluation is too weak to settle the small contrasts the recipe claims rely on.**
   - The only reference-based metrics are COMET-22 and chrF. COMET-22 is shown to be fooled in Swahili, and it shares a model family with a training reward.
   - No held-out metric from a different family is reported: reference-based MetricX-24 is a different model from the QE reward but still the same family, and there is no BLEURT-style or LLM-judge evaluation on all languages. The Llama-70B judge (Section 9) skips Swahili, Zulu, Chinese and Spanish, so it misses exactly the languages where the effect lives.
   - Human evaluation is still "TODO before submission" (Section 11). Even as designed, it covers only Spanish and Chinese, where Table 4 shows small or null C3-vs-C2/C4 effects, and not Swahili/Zulu/Gujarati, where the claimed benefit is.
   - The test sets are described only as "public WMT test sources" (Ethics) with 400 sources per direction. The WMT year, the source of the Swahili/Zulu/Gujarati references (WMT does not cover all of these), and the domain are not stated. Contamination of older WMT sets for Qwen2.5 and Llama-3.1 is not discussed.
   - All directions are English-to-X with English-only training prompts (Section 4). The audit has never been tested on into-English or non-English-source directions, where copying and wrong-language behave differently (copying English is "wrong language" only for X-to-English).

5. **Novelty relative to metric-gaming work is incremental.** Probing metrics with copies, truncations, repetitions and wrong-language outputs is the challenge-set paradigm (ACES, DEMETR; cited). Yan et al. (2023) and Pang et al. (2023) already show that optimizing against learned MT metrics finds such degenerate outputs. The new element is comparing against the initial policy's output rather than a reference translation, plus prospective scoring. That is a reasonable refinement. But given point 2, the practical decision it enables is not distinguished from "guard against everything in the challenge set".

Speculation, flagged as such: I suspect that a simpler pre-training check, the reward gap between the degeneration and the initial output (the "copy margin" of Sections 6-7), carries most of whatever predictive signal exists. The paper's own data on the MetricX-24 wrong-language margins (+0.549 vs +0.076, Section 9) point in that direction. The paper treats this only as exploratory.

## Required Revision

1. Reframe the claims or add evidence that the audit's selection matters.
   - Report safe-call accuracy against the empirical base rate for each failure type (for example, how often each type was realized in tasks the audit did not call safe versus tasks it did), and give per-type counts.
   - Report balanced accuracy and recall for the strengthening study (Section 8), not only for the 100-task subset.
   - If the audit cannot beat guard-everything (C5) on quality or cost, state plainly that the recommended recipe is "guard everything cheap". Present the audit as a diagnostic for which rewards are vulnerable, not as a guard selector, and adjust the title and abstract to match.
2. Strengthen the MT evaluation so that the claimed differences can be trusted.
   - Add at least one held-out reference-based metric from a different family on all 7 languages (plus Gujarati), for example reference-based MetricX-24 or an LLM judge covering Swahili/Zulu with a language-ID sanity check.
   - Report the test sets exactly: name, year, domain and reference provenance for each language.
   - Complete the human evaluation, and include at least one low-resource language (Swahili or Zulu), where the recipe claim actually lives.
   - Treat C3-vs-C2 differences of about 0.002 COMET-22 as null unless human or independent-metric evidence supports them.
3. Run the Gujarati-style test prospectively on languages or rewards not selected for having already shown the exploit, and include C5 and a single length guard as comparators.

## Recommendation Impact

If revision 1 showed that audit-selected guards beat guard-everything, or that safe calls carry information beyond the base rate, and revision 2 confirmed the low-resource gains with human judgments, I would move to Findings (3) or higher. As it stands, the methodological care and the padding lesson are worth publishing. But the central "audit-guided recipe" claim is not separated from the existing language-gate/guard practice, and the human evaluation is missing. An MT practitioner reading this paper would conclude "add a language-ID and length/copy guard to the QE reward and check rollout padding". The first part is already standard, and the audit itself would not change their practice.

## Minor (at most 3 bullets)

- The submission contains two "TODO before submission" placeholders (Section 11, human evaluation; Ethics, recruitment/consent/compensation). Reviewers will treat this as incomplete work, and the Ethics TODO could be a compliance problem.
- Internal-process language ("paper SSOT", "read from the protocol files", "the scorer verifies protocol hashes", "released code") appears in Section 4, Table 1 and Appendix A without a link or anonymized artifact. Either provide the anonymized artifact or cut the language. Table 7's "first TypesEarly failure types" row is garbled.
- Section 2 states that metric reliability "varies substantially across language pairs" with a single citation. The paper should also say why COMET-22 is trusted as the main quality signal for Swahili/Zulu/Gujarati when it is shown to fail in Swahili (Table 4). Relatedly, Table 2's two "corrected" rows mix tasks and cells in a way that is hard to read; a short caption example would help.

## ARR Scores

- **Soundness: 3/5.** The prospective protocol is rigorous and post hoc parts are disclosed. But safe-call reliability is not compared with the base rate, the recipe's audit-specific gains are within noise of guard-everything and a language gate, and the human evaluation is missing.
- **Excitement: 2/5.** For MT practitioners the actionable takeaways (cheap language/copy/length guards, checking rollout padding) are mostly known or incidental, and the audit's added decision value is not shown.
- **Overall Assessment: 2/5 (resubmit next cycle).** A careful, honest study whose headline framing outruns its evidence. With the base-rate analysis, a clearer separation from guard-everything, an independent metric and a completed human evaluation, it could be a solid Findings paper.
- **Reviewer Confidence: 4/5.** I know the MT metric and QE-reward literature well and read the paper carefully, but I could not check the code, data or test-set provenance.
