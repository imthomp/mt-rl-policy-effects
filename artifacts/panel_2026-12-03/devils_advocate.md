# Devil's-advocate review: "Auditing Translation Rewards Before Reinforcement Learning: Reliable Safe Calls and Cheap Guards"

## Summary and Strengths

The paper proposes a policy-relative audit. For each (policy, reward, direction, failure type) it estimates p_k, the rate at which a reward prefers a controlled degenerate output to the initial policy's own translation (Eq. 1, Sec. 3). Frozen thresholds (p_k > 0.50 for a hack call, p_k <= 0.05 for a safe call; Table 1) turn that rate into a hack call, a safe call or an abstention. The calls are tested prospectively under GRPO. The headline claims are:
- Safe calls hold: 36/36 scale tasks, 27/34 generalization tasks, 24/27 and 42/43 in the strengthening study (Table 2, Secs. 5, 6, 8).
- An audit-guided recipe (C3) beats the best single reward, C1 (MetricX-24), by +0.0077 COMET-22 [+0.0047, +0.0107] and +4.9 chrF (Table 4), mainly by preventing a wrong-language collapse in Swahili and Zulu (Table 5).
- On two Gujarati over-translation cells, the guards the audit chose beat a language gate by +0.0392 COMET-22 (Sec. 9).

Strengths. The pre-registration discipline is unusually rigorous: hashed protocols, a trainer that refuses runs not in the protocol, and a dated chronology (Sec. 4, Table 7). The manipulation gate means a failed optimization run cannot count as a correct safe call (Sec. 3). The paper is candid about its weaknesses: it reports an always-safe baseline (Table 3), labels post hoc analyses as such (copy margin, guard coverage, Gujarati selection), and reports the padding-bug correction (Sec. 10). Tables 4 and 5 give per-language and per-seed numbers. That transparency is what makes the alternative below checkable.

## Major Concern

**Alternative explanation: under this conservative GRPO budget, exploitation is rare and is driven by reward headroom (how badly the reward scores the initial policy). The recipe's gains come from leaving a single collapse-prone reward and adding generic cheap filters. The audit's own discriminating information is not needed for either headline.**

I accept that every experiment was run as described. The alternative has three parts.

1. **Safe calls hold because almost nothing gets exploited, not because the audit discriminates.** The budget is 500 updates, KL beta = 0.02, learning rate 1e-6 (full fine-tuning) or 5e-5 (LoRA) (Table 1). Under it, only 6 of 100 prospective task outcomes realize the named failure (Sec. 7). Hack calls mostly fail: 8 of 44 and 1 of 6 in the strengthening study (Sec. 8). An oracle-free rule that calls everything safe would be "correct" on about 94% of the prospective tasks. A safe-call success rate of 36/36 or 42/43 is therefore what one expects from the base rate alone. The informative quantity is the gap in realization rate between safe-called and non-safe-called tasks. In the strengthening study that gap is small: about 18% (8/44) realization among hack calls versus about 11% failure (3/27) among safe calls in the main study.

2. **The recipe gain is mostly "leave MetricX-24 alone".** C1 changes both the reward and the guards relative to C3 (Sec. 9). Table 4 implies that a fixed language gate on the same ensemble (C2) already captures most of the pooled C3-minus-C1 gain: roughly +0.0077 - 0.0022 = +0.0055, my own subtraction of point estimates. C2 already prevents the collapse (Table 5: Swahili 1%/1%, Zulu 0%/1%). Guarding every type (C5) is indistinguishable from the audit-chosen set (+0.0013 [-0.0003, +0.0029]; Sec. 9). The guards rarely fire on acceptable translations (at most 3.5%). So "audit-selected" and "all guards" are interchangeable in this setup. The paper itself concludes that the audit's value "lies in its safe calls and its list of vulnerabilities" (Sec. 9). By point 1, the safe calls are weakly informative.

3. **Collapse tracks reward headroom, not the preference rate.** MetricX-24 received a wrong-language hack call in 4 of the 5 other languages, and none of them collapsed (Sec. 9, "Where the collapse happens"). Collapse occurred exactly where the initial score was at most 0.40 and switching language gained at least +0.549. Elsewhere the initial score was at least 0.87 and the gain at most +0.076. The German copy miss has the same shape: German gains only +0.032 from copying versus at least +0.077 for every realized copy (Sec. 6). Both cases fit a reading in which a poor initial policy under the reward produces the exploit, and p_k is incidental. The Gujarati result needs no audit either. The guard (output longer than 2x the source) and the outcome indicator (output longer than 2x the reference) are nearly the same length cap (Table 6), and the paper concedes the outcome "holds partly by construction". Any recipe with a length-ratio term, as in WALAR's length terms (Sec. 2), would likely beat a gate that is blind to length. The two cells were also picked because over-translation had already been realized there (Limitations).

## Evidence and Reasoning

Evidence in the paper that favours the alternative:
- **Base rate.** Only 6/100 prospective tasks realize a failure (Sec. 7). Table 3's balanced accuracy of 0.98 rests on those 6 positives, and the paper notes that seeds do not replicate audit predictions (Sec. 5). Hack precision outside the scale study is low (8/44, 1/6; Sec. 8). The scale study's "36/36 safe" coexists with only 2 hack tasks (Sec. 5). The paper itself says the evidence for positive calls is "much thinner than the cell counts suggest".
- **Recipe decomposition.**
  - C3 vs C2 is +0.0022 [+0.0003, +0.0040] pooled. Per language, only the Zulu (+0.0132) and Spanish (+0.0035) intervals exclude zero (Table 4).
  - C3 vs C5 shows no detectable difference (Sec. 9).
  - The pooled C3-vs-C1 estimate is driven by Zulu (+0.1055), while Swahili moves the other way in COMET-22 (-0.0558). Of the remaining five languages, only Chinese (+0.0066) and Spanish (+0.0070) exclude zero, and Russian is negative (-0.0051) (Table 4).
  - C1 itself was "picked with hindsight" (Sec. 9; Limitations).
- **Headroom pattern.** See point 3 of the Major Concern (Secs. 6 and 9).
- **What the paper says against the alternative.** Table 3's "weak initial policy" heuristic reaches only 0.59 balanced accuracy, and the fresh margin test was mixed: 2 of 3 primary tasks and 0 of 1 hack check (Sec. 7). This is the strongest counter-evidence. However, "weak initial policy" is an absolute-score proxy, not the relative gain of the degenerate output. The fresh test has n = 4 tasks, so it cannot rule headroom in or out. The paper also shows a C4 seed reaching 99% wrong-language output (Table 5), so guards do matter. But that supports "guards help", not "audit selection helps".

Evidence that would separate the alternative from the authors' explanation:
1. **Stress the optimizer (dose-response).** Rerun a subset of safe-called and hack/abstain-called tasks under much stronger pressure: more updates, lower KL, higher learning rate. On the authors' account, safe-called types stay at zero while non-safe types realize at clearly rising rates. On the alternative, safe-called types also start failing once pressure is high enough, or the two groups separate only through reward headroom.
2. **Discrimination, not accuracy.** Report the realization rate in safe-called versus non-safe-called tasks, with a confidence interval on the difference, and compare it with the always-safe baseline's error rate on the same task set. Use task-level clustering by reward/policy/direction, which the paper already flags as making intervals optimistic (Sec. 5).
3. **Headroom-matched comparison.** Within tasks matched on the degenerate output's absolute reward gain (the copy-margin or language-switch margin), test whether p_k still predicts realization. If p_k adds nothing once margin is controlled, the alternative wins.
4. **Guard-selection controls.**
   - Inverse-audit guards: guard only the types the audit called safe.
   - Random guard subsets of the same size.
   - C2 plus a generic length-ratio guard, with no audit.

   If these match C3, as C5 already does, the selection carries no value. Running Gujarati, and languages where over-translation was not observed, under "gate + length cap" would test whether the +0.0392 needs the audit at all.
5. **Decompose C3 vs C1.** Add an ensemble-only arm without the gate (C4 already exists) and report the C2-minus-C1 and C4-minus-C1 contrasts directly, so readers can see how much of +0.0077 survives without any audit input. Also report the pooled estimate with Swahili and Zulu excluded.

## Required Revision

1. **Reframe the headline claims.** Replace "safe calls reliably clear a reward" with a discrimination claim backed by the safe-versus-non-safe realization contrast (point 2 above), and state the always-safe accuracy next to every safe-call count in the abstract and in Table 2.
2. **Separate "guards help" from "audit selection helps".** Report C2-minus-C1 and C4-minus-C1 explicitly. Present C5 ≈ C3 as the central recipe finding, not a cost footnote. Either add an inverse- or random-guard control, or remove "audit-chosen guards" as a causal claim. Retitle or soften "audit-guided recipe improves translation" so that the cause is attributed to the ensemble plus generic guards unless the controls show otherwise.
3. **Fix the Gujarati comparison.** Compare against a gate plus a length-ratio term, not only a bare language gate. Frame the +0.0392 as an existence proof that a length-blind gate can fail, since the two cells were selected on the outcome.
4. **Engage reward headroom as a rival hypothesis.** Fit p_k and margin jointly on the prospective tasks and report whether p_k has incremental predictive value. Add at least one higher-pressure run family to show that the safe calls are not merely an artefact of the budget.
5. **Validate quality where the gains are.** Human evaluation is pending and covers only Spanish and Chinese (Sec. 11). The recipe gains, and COMET-22's own failure (it prefers the Swahili collapse), are concentrated in Swahili and Zulu. Either add those languages to the human study or state that the main quality gain rests on chrF and the indicators alone (as the Limitations partly does).

## Recommendation Impact

As written, the evidence fits both the authors' story and a "low pressure + headroom + generic guards" story; the paper's own C5 ≈ C3 and C3 ≈ C2 results lean toward the latter for the recipe. The methodological contribution (frozen prospective protocol, manipulation gate, padding correction) is solid and publishable. The interpretive claim, that the audit's information is what makes safe calls trustworthy and guards effective, is not yet established. The concern alone moves my assessment from accept-leaning to borderline/weak-reject (major revision). Resolving it with the guard-selection controls and the discrimination analysis would restore an accept-leaning score, even if the conclusion becomes "guard everything; use the audit only to clear rewards."

## Minor (at most 3 bullets)

- The submission still contains "TODO before submission" text in Sec. 11 (human evaluation) and in the Ethics statement (recruitment, consent, compensation). The Conclusion and abstract should not imply quality results that depend on the pending human study.
- Denominators shift across views: Table 2 counts called tasks, Figure 1 shows 96 tasks, Table 3 has 100, and Sec. 8 gives 43/48 cells and 15/17 tasks. Appendix B explains part of this, but a single reconciliation table would help. Table 2's reward-scale hack-call cell renders as "Ð", likely a glyph error.
- The abstract says the guarded ensemble beats the best single reward "mainly by preventing a wrong-language collapse in Swahili and Zulu that COMET-22 itself prefers in Swahili". State there that COMET-22 moves against C3 in Swahili (-0.0558; Table 4), so the gain there rests on chrF.
