# ARR review: "Auditing Translation Rewards Before Reinforcement Learning: Reliable Safe Calls and Cheap Guards"

Reviewer expertise: RL for LLMs (RLHF, GRPO/PPO, reward models, reward hacking and overoptimization). Not an MT specialist.

## Summary and Strengths

The paper proposes a "policy-relative audit" (Sec. 3, Eq. 1): for a reward r, an initial policy, a direction and a named failure type k, estimate p_k, the probability that r scores a hand-built degenerate output h_k(x) (source copy, truncation, repetition, refusal, and six more added later; Table 6) above the initial policy's own translation. A frozen rule maps p_k to hack (>0.50), safe (<=0.05) or abstain. The calls are then tested prospectively with GRPO on Qwen2.5 0.5B-7B and Llama-3.1-8B policies, with XCOMET, CometKiwi and MetricX QE rewards (Secs. 5-8). A recipe guards every failure type the audit does not clear (Sec. 9). Headline results: safe calls held in 36/36 scale tasks, 27/34 generalization tasks and 42/43 second-family tasks. Hack calls are mostly not realized (8/44 and 1/6 in Sec. 8). The guarded ensemble beats the hindsight-best single reward by +0.0077 COMET-22, mainly by preventing a MetricX-24 wrong-language collapse in Swahili and Zulu (Tables 4-5).

Strengths:
- The process is unusually disciplined for reward-hacking work. Protocols and predictions are hashed before training, the trainer refuses unpinned runs, amendments and post hoc analyses are labelled (Sec. 4 "Freezing procedure", Table 7), and a manipulation check requires the assigned reward to rise, so a failed optimization does not count as robustness (Sec. 3). I would like more RL papers to do this.
- The authors report negative results honestly: the reachability probe failed calibration (Sec. 6), the fresh copy-margin test was mixed (Sec. 7), guarding everything (C5) matches audit-selected guards (Sec. 9), and the truncation indicator misfires on cleanups (Sec. 6).
- The padding-bug section (Sec. 10) is a useful cautionary result. A right/left padding mismatch between training and evaluation produced a spurious refusal collapse, and the authors reran 45 experiments. Rollout provenance is an under-discussed confound in reward-hacking studies.
- The copy-margin observation (Sec. 6, and Sec. 9 "Where the collapse happens") is the most RL-relevant finding. Whether an exploit is realized tracks how much reward it gains over the current policy output (>= +0.077 for realized copies vs +0.032 for the German miss; >= +0.549 vs <= +0.076 for the wrong-language collapse), not just whether the reward prefers it.

## Major Concern

**The headline claim, "reliable safe calls" (title, abstract, Sec. 5 "Safe calls transfer", Conclusion), is tested under optimization pressure too weak to separate a reliable audit from a regime in which almost nothing gets hacked. As a result, the safe-call scorecard carries little information about what GRPO will or will not exploit.**

In overoptimization terms (Gao et al., 2023, which the paper cites), a claim that a reward "cannot be gamed" for failure k is a claim about the proxy-gold curve far out in KL. That is the regime where hacking appears. The paper tests only the low-KL start of that curve, and its own numbers show that hacking is rare in this regime whatever the audit says:

- Hack calls are mostly not realized: 8 of 44 and 1 of 6 (Sec. 8). Only 6 of 100 prospective tasks realize any named failure (Sec. 7). If the optimizer rarely realizes even the failures the reward strongly prefers (p_k > 0.5, sometimes >= 0.98), then the absence of failures the reward rarely prefers (p_k <= 0.05) is close to guaranteed. An "always safe" predictor would also be right on these tasks.
- The paper has no condition in which safe calls could plausibly fail. Its explanation for unrealized hack calls ("within the training budget, few came true", "a hack call marks a vulnerability... whether the policy finds the exploit within the training budget is a separate question", Sec. 8) applies equally to safe calls, but it is applied to only one side of the scorecard.

## Evidence and Reasoning

Evidence from the paper:
1. **Budget and regularization (Table 1).** 500 updates x 16 prompts x 8 generations (8k prompts, 64k rollouts), KL beta = 0.02, LR 1e-6 for full fine-tuning of the 1.5B policy, LoRA r=32 for 7B, max 256 new tokens. This is a light, KL-anchored run. Many current GRPO recipes for LLMs use beta = 0 or much longer horizons.
2. **Achieved reward gain (Table 8).** In every non-hacked scale run, the assigned reward rises by only +0.024 to +0.056. The single realized exploit raises it by about +0.25. The manipulation check requires only +0.01 (Sec. 3). Passing it shows the optimizer moved, not that it was pushed far enough for overoptimization.
3. **"94% of greedy outputs differ" (Sec. 3)** is not a measure of optimization strength. Small policy changes alter most greedy decodes token by token. KL to the initial policy, or a proxy-vs-gold curve over training, would be the right measure, and neither is reported.
4. **Imbalance (Table 3).** The audit's 0.98 balanced accuracy rests on about 6 positives. The safe-call Wilson bounds (0.90, 0.63, 0.72, 0.88) do not condition on any estimate of how often an uncalled failure is realized at this budget. The paper notes that tasks share rewards, policies and directions (Sec. 5), so the effective sample is smaller still.
5. **Exploits outside the probed constructions appear exactly where pressure is applied.** The unguarded ensemble drifted into English paraphrase that no indicator counts (Sec. 9). Over-translation in Gujarati was realized but no gate detects it. Hacks found by optimization tend to lie off the hand-built probe distribution. The Limitations section concedes that a safe call covers one construction. That concession conflicts with the word "reliable" in the title.

Speculation, flagged as such: the copy-margin findings suggest the realized-exploit rate is governed by the expected advantage of the exploit within a GRPO group, roughly P(policy samples it) x (reward gain over group mean). If so, safe calls hold mainly because a p_k <= 0.05 exploit almost never yields positive advantage near initialization. That would make them a statement about the initial policy's neighbourhood, not about the reward. Longer training moves the reference point, because p_k is defined against y_init, not the current policy. A reward that is safe against y_init may stop being safe against a later policy whose outputs score lower on some inputs, or whose distribution has shifted toward the degenerate region.

On generality: the audit is a policy-relative variant of challenge-set or behavioral testing of a reward model, i.e. pairwise preference accuracy on constructed negatives, anchored to the policy's own outputs. The anchoring is a sensible and portable idea. It applies to any RM where failure modes can be enumerated, such as length, sycophancy or refusal in RLHF. All evidence, however, is MT with QE rewards and a fixed probe set, so as submitted this is an MT case study. In the Sec. 9 recipe, the audit's selectivity adds nothing measurable over guarding everything (C5: +0.0013 [-0.0003, +0.0029]). The C3 vs C2 gain over a plain language gate is small (+0.0022). The practical contribution therefore reduces to "add cheap rule-based penalties for known failure types to a QE ensemble". The paper itself notes that WALAR (Liu et al., 2026) and Han et al. (2026) already use this idea in close form.

## Required Revision

1. **Run a stress arm that gives safe calls a real chance to fail**, and report results for each call type (safe, abstain, hack). On a subset of safe-called tasks, especially the strongest-preference rewards and the low-resource targets where collapse happened, use beta = 0 (or 10x smaller), 4-10x more updates, and optionally a higher LR. Report proxy reward, KL to the initial policy and gold metrics over training, in the style of Gao et al. If safe calls still hold where hack calls start to realize at higher rates, the title claim is earned. If not, the audit's validity horizon becomes a quantified result.
2. **Re-anchor the audit during training.** Recompute p_k against intermediate checkpoints, not only y_init, and show whether calls stay stable as the policy moves.
3. **Report the base rate and condition on it.** Give the realized-failure rate among abstentions and uncalled cells at the same budget, and evaluate safe-call precision against it, not only against "always safe".
4. **If the arms above are infeasible, narrow the claims.** Change "reliable safe calls" to "safe calls held at the tested (low-KL) budget" in the title, abstract and Conclusion. State the realized-exploit base rate wherever safe-call accuracy is reported.
5. **Complete the human evaluation and the ethics TODOs** (Sec. 11, Ethics statement). The low-resource recipe result rests on chrF plus indicators because COMET-22 prefers the collapsed Swahili outputs (Sec. 9, Limitations), so human judgment is load-bearing there, yet the human study covers only Spanish and Chinese.

## Recommendation Impact

The major concern decides my score. With a stronger-pressure arm (Revision 1) showing safe calls survive while hack-call realization rises, or with claims narrowed accordingly (Revision 4) plus completed human evaluation, I would move from 2.5 to 3.5 (solid Findings, borderline main). Rigor of process is not the issue. The issue is that the evidence regime cannot distinguish the claimed property from "short KL-regularized GRPO rarely hacks anything".

## Minor (at most 3 bullets)

- The copy-margin / expected-advantage view is the paper's most interesting RL insight, but it is scattered across Secs. 6, 7 and 9 and labelled exploratory. A single frozen test of propensity x margin as the predictor, which the paper notes Lyu et al. (2026) motivate, would be more useful than separate tests of propensity alone and margin alone.
- Related work on reward overoptimization stops at Gao et al. (2023) and Skalse et al. (2022). The C2-C4 ensemble-plus-guards design should be discussed against the RLHF literature on reward-model ensembles and composite/constrained rewards as overoptimization mitigations. The KL coefficient's role as a confound for "safe" outcomes should be stated explicitly in Sec. 3.
- The abstract's "safe calls held in 36 of 36 scale tasks" sits next to "27 of 34", where all 14 failed cells come from a redefined truncation indicator (Sec. 6). Report safe-call accuracy with and without that indicator in one place (e.g., Table 2) so readers can see that the 27/34 is an indicator-validity issue, not an audit failure.

## ARR Scores

- **Soundness: 3/5.** The preregistration and the scoring pipeline are exemplary. The main "reliable safe calls" claim is supported only at a low-KL, short-horizon budget where the realized-hack base rate is about 6%.
- **Excitement: 2.5/5.** The policy-relative anchoring and the margin/advantage observation are interesting to the RL community. As submitted, though, it is an MT-specific case study, and the recipe's gain does not depend on the audit's selectivity (C3 matches C5).
- **Overall Assessment: 2.5.** Between resubmit and Findings. The process is strong, but the headline claim outruns the optimization regime tested, and human evaluation and ethics sections are still TODO.
- **Reviewer Confidence: 4/5.** I am confident about the RL and overoptimization methodology. I am less expert on MT metric and QE specifics such as GlotLID thresholds and COMET-22 behaviour on low-resource targets.
