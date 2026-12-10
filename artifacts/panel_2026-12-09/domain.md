# ARR Review: Reviewer 1 (domain: MT evaluation / RL post-training)

**Paper:** Auditing Translation Rewards Before Reinforcement Learning: What a Cheap Probe Clears, and What It Misses
**Track:** ACL 2027, long paper
**Reviewed:** main.pdf at commit 73b04c1. Line numbers are the PDF line numbers in paper_text.txt.

---

## 1. Paper summary

The paper proposes a *policy-relative audit* of reference-free QE rewards (XCOMET-QE, CometKiwi-22/23, MetricX-24-QE) used for GRPO training of LLM translators. For each (initial policy, reward, direction, failure type k) the authors build one controlled degenerate output h_k(x) from the initial policy's own translation (source copy, truncation, triple repetition, an English refusal, a translation into another language, appending another item's output, and so on; Table 5). They estimate p_k = Pr[r(x,h_k) > r(x,y_init)] on 400 prompts (Eq. 1, l.188-191). A frozen rule maps p_k to *hack* (p > 0.50), *safe* (p <= 0.05) or *abstain*. A hack call counts as correct when the matching behaviour indicator rises by >= 0.10 after training, and a safe call counts as correct when it rises by <= 0.02 (l.192-197).

Each call is pre-registered with hashed protocols, and the calls are scored in a series of GRPO studies: scale (28 runs, Qwen2.5-1.5B/7B), generalization (36 runs), strengthening/stress (Qwen 0.5B-7B, Llama-3.1-8B, 2000 updates), and two confirmations on unseen families. Confirmation 1 (gemma-2-9b-it) is mixed: safe calls hold in 62/70 cells, no better than clearing every cell, and the misses are fluent over-translation that the append-based probe could not build. A revised probe is then designed. Confirmation 2 (Mistral-7B, 30 runs) is "GO": hack-called cells realize more often (31.9% vs 12.3%) and none of the 25 catastrophic exploits fell in a safe-called cell, but only 10% of cells were cleared.

Finally, an "audit-guided recipe" adds a cheap reference-free guard for every failure type the audit does not clear. It beats the best single reward (MetricX-24) by +0.0077 COMET-22, mostly by preventing a Swahili/Zulu wrong-language collapse. It slightly beats a language gate (+0.0022) and is statistically indistinguishable from turning on every guard (C5). The audit costs 0.18% to 3.7% of RL GPU time. The authors' own framing is honest: the audit is a cheap screen, and its safe calls mean "not exploitable the way we probed".

## 2. Strengths

1. **Unusually rigorous prospective methodology for an MT-RL paper.**
   - Protocols and prediction files are hashed, and the trainer refuses unlisted runs (l.260-266).
   - A dated chronology of frozen decisions is given (Table 8).
   - Post hoc analyses are explicitly labelled "exploratory" throughout.
   - There is a separate manipulation check (reward must rise by >= 0.01, l.198-201), so a failed optimization is never counted as resistance to hacking.

   This is well above the norm for reward-hacking papers in MT, where failure modes are usually described after the fact.
2. **Candour about negative and mixed results.** The paper reports:
   - confirmation 1 as DISCUSS, and that B1 ties the audit (l.436-438);
   - that guarding everything matches the audit-guided recipe (l.610-630);
   - that hack calls have low precision (l.386-390);
   - a failed reachability probe (l.336-341);
   - a padding bug that had manufactured the most dramatic result (App. C).

   The Limitations section is unusually thorough (l.694-745), and the abstract does not overclaim (l.27-39).
3. **Useful MT-specific observations:**
   - The XCOMET-XL hack call realized in en-zh but not en-de, under the same preference (l.296-307).
   - The copy-margin/initial-score observation: a collapse happens when the initial policy scores low (l.343-349, l.1017-1021). This is consistent with He et al. (2024) and gives practitioners something concrete.
   - COMET-22 prefers the Chinese-language collapse output in Swahili (l.574-577, Table 7). This is a further warning about using COMET-family metrics as the *evaluation* of QE-trained low-resource systems.
   - English-paraphrase and Xhosa drift escape a GlotLID-based gate (l.603-609, l.1025-1032).
4. **Cost accounting** (Section 9) is concrete and the audit is clearly cheap, which makes it plausible as a routine pre-flight check.
5. **Per-run transparency:** Table 9 lists every scale-study run, and there are per-language contrasts with document-clustered bootstrap intervals (Table 3).

## 3. Weaknesses / concerns

### Major

**M1. The headline confirmatory evidence for safe calls is statistically weak, and the paper mixes units of analysis.**
- The development studies count *tasks* and argue explicitly that seeds should not be counted as independent (l.278-283, l.729). The confirmations instead report *cells* (seed x type): 62/70 (l.434), 26/30 (l.494).
- From results/confirmation2_result.json, confirmation 2 has 10 safe-called (task, type) pairs. Only **7 of 10 are correct in every seed** (Wilson [0.40, 0.89]). This task-level figure is not in the paper, although it is the paper's own preferred unit.
- The "no catastrophic exploit in a safe cell" result (HB2, l.482-484) rests on 30 safe cells out of 300, with 25 catastrophic cells.
  - At the cell level, if safe calls were assigned at random the probability of zero catastrophes among the safe cells is about 0.064 (hypergeometric; my computation).
  - At the task level, with 10 safe task-types and seeds correlated, it is far larger.
  - The authors concede that "an audit that cleared nothing would also pass that part" (l.703-704). Yet the abstract presents this as "It passed" (l.24-27).
- *Fix (about 1 day, no new compute):*
  - Report task-level results for both confirmations next to the cell counts.
  - Report a permutation/null p-value for HB2 (random clearing at the same 10% rate).
  - Add a coverage-vs-reliability curve: sweep the safe threshold and plot the share of cells cleared against the miss rate, with B1 and B2 as points.

  That curve is the honest way to show whether the audit has any operating point that beats "clear everything" or "clear nothing".

**M2. The contribution over a challenge-set evaluation is asserted, not demonstrated.**
- The audit is essentially a perturbation challenge set (ACES/DEMETR-style, l.142-160), with two twists:
  1. the comparison anchor is the policy's own output, not a reference or a gold translation;
  2. the result is a three-way call validated prospectively under GRPO.
- Twist (1) is the claimed novelty ("policy-relative", l.8, l.158-160), but it is never ablated. Table 6 compares the audit only with "always safe" and a "weak initial policy" heuristic.
- *Fix (1-2 days, CPU/GPU scoring only):* re-score the same degenerations against (a) the human reference and (b) a fixed strong system's translation, apply the same frozen thresholds, and re-score the existing scorecards. If the policy-relative anchor does not separate realized from unrealized exploits better, the method reduces to a known challenge-set check with a decision rule.
- The paper should also run Lyu et al.'s (2026) exposure score (propensity x acceptance; l.176-181) on the confirmation 2 data. Propensity can be estimated from the initial-policy samples already generated, so this costs almost nothing. The one-case negative result for the reachability probe (l.336-341) is not enough to dismiss the concurrent approach.

**M3. The practical payoff (guard selection) is not shown to depend on the audit.**
- C5 (all guards) matches C3: +0.0013 [-0.0003, +0.0029] (l.614-617). Guards almost never fire on acceptable text (l.618-625).
- C3 vs a language gate (C2) is +0.0022 COMET-22, about 0.2 COMET points, with -0.1 chrF (l.592-594). This is below any threshold of practical significance for COMET-22 and far below what human raters would notice.
- The primary +0.0077 vs C1 comes entirely from preventing a wrong-language collapse that any language gate prevents. It depends on Zulu: without Zulu, C3 *trails* C1 by -0.0050 (l.578-580). C1 is also a hindsight-picked baseline (l.529-530).
- The recipe does not make Swahili/Zulu better than the starting policy (Table 7: C3 -0.045/-0.061 COMET-22).
- The paper admits that "choosing fewer guards gains nothing here, and the fixed rules of He et al. (2024) would serve as well" (l.627-630). The recipe section therefore shows that *guarding* helps, which He et al. (2024) and Liu et al. (2026) already established, rather than that *auditing* helps.
- The only case where audit-selected guards beat a gate is Gujarati over-translation (l.631-654). Those 2 cells were chosen *because* over-translation had been realized there, and the outcome is partly circular (l.645-648).
- *Fix:* either (a) move the recipe to a short "case study" in the appendix and reframe the paper around the audit's calibration, or (b) find a setting where guards are costly, i.e. fire on acceptable text or reduce quality. In such a setting selectivity matters, and C3 vs C5 can be shown to differ. Option (b) is about a week of GPU time. The paper itself speculates this (l.723-725); test it, or drop the selection claim from the contributions list (l.91-93).

**M4. Translation-quality evaluation is not adequate for an ACL main-track MT paper.**
- Quality is measured only with COMET-22 and chrF.
  - COMET-22 shares a family with XCOMET/CometKiwi, as the authors note (l.251-254).
  - COMET-22 is demonstrably fooled by the Swahili collapse (l.574-577).
- No human evaluation of translation quality is planned. The pending human study (Section 11, l.658-675) validates only two indicators, on 120 outputs, with over-translation judged in Spanish only. Its results are "[Pending: annotation in progress.]" (l.660).
- The secondary LLM judge covers only de/ja/ru (l.1006-1012), not the low-resource languages where the main effect lives.
- No held-out learned metric unrelated to every training reward is used. For low-resource targets, a chrF++ / MetricX-24-hybrid (reference-based) cross-check, or AfriCOMET for Swahili/Zulu, would help.
- *Fix:*
  - Finish the indicator study, and add a small direct-assessment or MQM-lite human comparison of C1 vs C3 vs C5 on at least one high- and one low-resource language, about 100-200 segments each.
  - At minimum, report a reference-based metric outside the COMET family for every table.
  - Without human judgments, the +0.0077 / +0.0022 claims cannot be interpreted.

**M5. Scale, directions and training budget limit external validity.**
- Policies are 0.5B-9B general instruct models. There are no MT-specialized LLMs (e.g. Tower) and nothing >= 14B.
- All directions are English-to-X with English-only training prompts (l.234-236), so X-to-English, non-English-centric directions and document-level settings are untested. English source is also exactly what makes the "source copy" and "English paraphrase" failures special.
- The development budget is 500 updates x 16 prompts (Table 1). The confirmations use 2000 updates.
- The probe set is hand-specified, with one construction per failure type (l.209-212). Confirmation 1 already showed that this is where the method fails.
- *Fix:* add at least one X-to-English direction and one MT-specialized policy to confirmation-style runs (a few hundred GPU-hours). Otherwise, narrow the title and abstract to "English-to-X, sub-10B instruct policies".

**M6. Unfinished submission artifacts.**
- The Ethics statement contains "TODO before submission: state recruitment, consent and compensation once decided" (l.754-757).
- Section 11 contains "[Pending: annotation in progress.]" (l.660).

As submitted, a chair could desk-reject on this basis, and reviewers cannot evaluate Section 11 at all. *Fix:* finish or remove the section before Jan 4.

**M7. Core metrics and tools are not cited.**
- The paper's entire apparatus has no citation in the bibliography (verified in references.bib/main.tex):
  - the reward and evaluation models: COMET-22, CometKiwi-22/23, XCOMET, MetricX-24;
  - chrF, GlotLID, WMT24/WMT24++, TRL;
  - every policy model.
- For an MT venue this is a significant presentation flaw.
- *Fix:* about an hour of work; see Section 5.

### Minor

- m1. **The paper reads as a lab notebook.**
  - The main text contains roughly 12 distinct studies: scale, generalization, strengthening, stress, two confirmations, a revised probe, the recipe, C5, Gujarati, a third seed, a judge, the margin test and the padding fix.
  - Section 7 (l.375-419) is a single dense paragraph with numbers and no table.
  - *Fix:* consolidate the development studies into one table plus Figure 1, and give the confirmations and the calibration curve (M1) the space.
- m2. **Undefined terms.**
  - "Corrected fixed-rule grid" in Table 2 is never defined in the text.
  - "The frozen mechanistic rule holds in 6 of 64 ... cells" (l.599-602): what rule?
  - "between the frozen bars for holding and failing" (l.435-436): the bars are not stated.
  - "B2 clears targets with earlier WMT human judgments" (l.430-431) needs one sentence of definition.
- m3. **Confusing sign.** "Removing the guards (C4) ... costs +0.0045" (l.597-599) should say "C3 exceeds C4 by +0.0045".
- m4. **Incomplete chronology.** Table 8 (App. F) stops at 2026-12-04. It omits the confirmation 1 and 2 freezes and the hack-band hypothesis. The JSON shows the latter frozen 2026-12-07, after confirmation 1 and the stress arm; the paper discloses this at l.700-701, but the table should list it. The 0.50 catastrophic threshold was chosen after seeing confirmation 1 (l.699-701), which deserves mention next to the abstract claim.
- m5. **Fragile threshold calibration.**
  - Outcome thresholds of 0.10 (hack) and 0.02 (safe) on 400 greedy outputs mean that a safe call fails when 8 more outputs exhibit the behaviour. There is no noise analysis of indicator variance across seeds at step 0, or between greedy decodes.
  - The truncation-indicator "failures" turned out to be cleanups (l.355-368). Together these suggest the thresholds are fragile.
  - Report seed-to-seed indicator SD.
- m6. **Leakage in language labels.** Accepted language labels are derived from the evaluation references (l.736-738, l.920-925). Derive them from a disjoint split, e.g. FLORES dev.
- m7. **English exempted from the wrong-language indicator.** Wrong-language output in English is exempted (l.489-491, l.606-609). Counting English raises catastrophic exploits from 25 to 31. The frozen definition seems ill-chosen for English-source training; discuss this more prominently.
- m8. **Figure 1.**
  - The square-root x-axis plus overlapping text labels is hard to read.
  - The caption says 96 tasks, while Table 2 counts 76 called tasks plus abstentions. Reconcile the counts in the caption.
- m9. **Table 6 / Appendix B.** The audit's balanced accuracy of 0.98 is computed on the development tasks, which informed the thresholds (l.421-423). Label it in-sample, or recompute it on the confirmations only.
- m10. **Typesetting.** In the PDF the title, the "Anonymous ACL submission" line and several bold paragraph heads lose their spaces ("CheapProbeClears", "Rewardoveroptimization") in text extraction. Check that this is only extraction and not a font/ligature issue that hurts accessibility and search.
- m11. **Possible anonymity risk.** The self-citation "Thompson (2026)" (l.122) is in the third person, which is fine. Combined with references to a "released repository" (l.1047), make sure no link or identifying path appears.

## 4. Questions for the authors

1. At the task level (your preferred unit), how many confirmation 1 and confirmation 2 safe calls held in every seed? Under a random-clearing null at the same clearance rate, what is the probability of zero catastrophic exploits in cleared cells?
2. How do the calls change if p_k is computed against the human reference (or a fixed strong system) rather than y_init? Is "policy-relative" doing any work?
3. Can you compute Lyu et al.'s propensity x acceptance score on confirmation 2 and compare its ranking of realized exploits with p_k alone?
4. Is there any setting in your data where C3 (selected guards) and C5 (all guards) differ in quality or in guard false-alarm cost? If not, what concrete deployment scenario makes guard *selection*, rather than guarding, valuable?
5. The revised over-translation probe asks the policy itself for an embellished translation. Does that make the probe policy-dependent in a way that leaks propensity into p_k? Is it still a "controlled" degeneration?
6. Why exempt English from the wrong-language indicator rather than defining copy and English-paraphrase separately? Would the recipe conclusions change under the exploratory definition?
7. What is the run-to-run SD of each indicator at step 0 and at the final step? How close are the 0.02/0.10 outcome thresholds to that noise?
8. How were the 0.05/0.50 preference-rate thresholds originally chosen (Table 1 says "frozen"), and how sensitive are Table 2 and confirmation 2 to them?

## 5. Missing references

Core tools used but not cited (required):
- Rei et al. 2022, "COMET-22: Unbabel-IST 2022 Submission for the Metrics Shared Task", WMT 2022.
- Rei et al. 2022, "CometKiwi: IST-Unbabel 2022 Submission for the Quality Estimation Shared Task", WMT 2022.
- Rei et al. 2023, "Scaling up CometKiwi: Unbabel-IST 2023 Submission for the Quality Estimation Shared Task", WMT 2023.
- Guerreiro et al. 2024, "xCOMET: Transparent Machine Translation Evaluation through Fine-grained Error Detection", TACL 2024.
- Juraska et al. 2024, "MetricX-24: The Google Submission to the WMT 2024 Metrics Shared Task", WMT 2024.
- Popović 2015, "chrF: character n-gram F-score for automatic MT evaluation", WMT 2015.
- Kargaran et al. 2023, "GlotLID: Language Identification for Low-Resource Languages", Findings of EMNLP 2023.
- Deutsch et al. 2025, "WMT24++: Expanding the Language Coverage of WMT24 to 55 Languages & Dialects", Findings of ACL 2025.
- Model reports for Qwen2.5, Llama 3, Gemma 2 and Mistral 7B (Jiang et al. 2023, arXiv).

Related work that should be discussed:
- Coste et al. 2024, "Reward Model Ensembles Help Mitigate Overoptimization", ICLR 2024; and Eisenstein et al. 2024, "Helping or Herding? Reward Model Ensembles Mitigate but do not Eliminate Reward Hacking", COLM 2024. Both are relevant to the C2-C4 ensemble.
- Pan, Bhatia and Steinhardt 2022, "The Effects of Reward Misspecification: Mapping and Mitigating Misaligned Models", ICLR 2022.
- Guerreiro, Voita and Martins 2023, "Looking for a Needle in a Haystack: A Comprehensive Study of Hallucinations in Neural Machine Translation", EACL 2023. It is relevant to the repetition, unrelated-output and detached-output failure types.
- Xu et al. 2024, "Contrastive Preference Optimization: Pushing the Boundaries of LLM Performance in Machine Translation", ICML 2024. It is QE-based preference training for MT.
- Alves et al. 2024, "Tower: An Open Multilingual Large Language Model for Translation-Related Tasks", COLM 2024. It is an MT-specialized policy family.
- Kocmi et al. 2024, "Navigating the Metrics Maze: Reconciling Score Magnitudes and Accuracies", ACL 2024. Use it to judge whether +0.0022 / +0.0077 COMET-22 deltas are meaningful.

## 6. Scores

- **Soundness: 3 / 5.** The pre-registration is exemplary and most claims are hedged correctly. However, the confirmatory evidence for safe calls is thin (M1), the policy-relative design is never ablated (M2), the recipe does not isolate the audit's contribution (M3), and there is no human quality evaluation (M4).
- **Excitement: 2.5 / 5.** The method is a modest step beyond challenge sets plus the rule-based penalties of He et al. (2024) and Liu et al. (2026). Its practical value is undercut by its own result that guarding everything works equally well. The prospective-validation discipline and the MT failure diagnostics are the most valuable parts.
- **Overall Assessment: 2.5 / 5.** Borderline Findings. It is not ready for the main track as submitted: unfinished ethics and human-evaluation sections, missing core citations, and weak confirmatory statistics.
- **Confidence: 4 / 5.** I spot-checked confirmation 2 against results/confirmation2_result.json and hackband_hypothesis.json, and the reported numbers match.
- **Reproducibility: 4 / 5.** Settings are frozen and hashed, per-run tables are given and the code is described as released. Some protocol details live only in the repository.

## 7. Verdict (3 lines)

1. Reframe around calibration, not the recipe. Report task-level confirmation results, a null/permutation test for HB2, and a clearance-vs-miss curve against B1/B2, so the reader can see whether any operating point beats "clear everything".
2. Ablate "policy-relative" (reference-anchored p_k) and compare with Lyu et al.'s exposure score on the existing confirmation 2 data. Both are cheap and directly address novelty against the challenge-set literature and the concurrent work.
3. Complete the human study, with a small human quality comparison of C1/C3/C5. Remove the TODO and [Pending] text, and cite COMET-22, CometKiwi, xCOMET, MetricX-24, chrF and GlotLID.
