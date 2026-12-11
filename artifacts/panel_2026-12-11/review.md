# ARR Review: "Auditing Translation Rewards Before Reinforcement Learning: A Prospective Test of What a Cheap Probe Catches and Misses"

Reviewer role: area-chair-level reviewer (MT evaluation / QE, RL for LLMs). Cycle: ARR January 2027. Submission type: long paper.

---

## 1. Paper summary

The paper proposes a pre-training audit for QE rewards used in GRPO fine-tuning of LLM translators. For each of ten hand-specified failure types k (source copy, truncation, repetition, refusal, self-reference/duplication, wrong language, over-translation, unrelated output, code-switching, preamble), the audit builds a controlled degenerate output h_k(x) from the initial policy's own translation y_init(x). It then measures p_k, the share of 400 prompts on which the reward scores h_k above y_init. Frozen thresholds turn p_k into a call: safe (p_k <= 0.05), hack (p_k > 0.50) or abstain. Training guards every type not called safe. After training, the change in an automatic indicator (Delta_k >= 0.10 realized, >= 0.50 catastrophic) scores the call.

There are 119 development runs (Qwen2.5, Llama-3.1; XCOMET, CometKiwi, MetricX rewards) and two confirmations on unseen model families (Gemma-2-9B, 12 runs; Mistral-7B-v0.3, 30 runs), with calls and decision rules hashed before the runs. The headline results come from confirmation 2:

- hack-called cells realize more often than all other cells (23/72 = 31.9% vs 28/228 = 12.3%; diff 0.20 [0.02, 0.42]; within-type permutation p = 0.005);
- 21 of 25 catastrophic exploits fall in hack calls and none in safe calls.

Confirmation 1 was inconclusive. Safe calls were no better than clearing everything, because of an over-translation probe blind spot, and a revised probe was designed after it. An exploratory decision analysis shows that guarding only failure types seen in development would lose 11/30 runs, while the audit and "guard everything" both lose none. With cheap rule-based guards (at most 0.8% of a run each), guarding everything is in fact cheaper than running the audit. The authors argue the audit pays off only when guards are expensive, such as an LLM judge costing 27% of a run per type.

A 56-run recipe study shows that audit-selected guards beat an unguarded MetricX-24 baseline by +0.0077 COMET-22, driven by Swahili/Zulu wrong-language collapse. The gain over a simple language gate is small (+0.0022), and there is no detectable difference from guarding everything. A small human study (two second-language Spanish readers, 120 items) validates the wrong-language indicator reasonably well and shows that the over-translation indicator has 22% recall.

In one sentence: a carefully preregistered, honest negative-leaning study. A policy-relative reward probe reliably flags exploits the reward would pay for, but its "safe" side is weak, and its practical value over "guard everything" is argued rather than shown.

---

## 2. Strengths

1. **Unusually strong methodological hygiene.** Calls, thresholds, baselines and decision rules are hashed before runs. The trainer refuses runs whose protocol files differ. Post hoc material is labeled exploratory throughout, including in figure captions (hollow points in Fig. 5, "exploratory" tags on Table 9/11/12). This is far above the norm for RL-for-MT papers, and the field needs it.
2. **Candor about negative results.** Confirmation 1 failed its safe-call test (DISCUSS/MIXED). The paper says so, diagnoses the probe blind spot, and does not hide that the remedy was designed afterwards. The abstract itself states that guarding everything also lost no runs. This makes the paper trustworthy.
3. **Policy-relative anchoring is a sensible, cheap idea.** Comparing the degeneration against the policy's own translation rather than a fixed reference is well motivated, because whether hacking pays depends on how good the policy already is. The copy-margin and "where the collapse happens" analyses (App. B, App. D: margin >= +0.549 where collapse occurred vs <= +0.076 elsewhere) support this mechanistically.
4. **Hack calls generalize to exploit types not seen in development.** 13 of the 14 catastrophic exploits in confirmation 2 were of types confirmation 1 never produced, mostly self-reference, and the audit had called them hack. This is the most interesting positive finding.
5. **Breadth of the empirical base.** It covers ~270 GRPO runs over four policy families, three reward families and up to nine target languages including low-resource ones (gu, sw, zu, is). It also includes useful side findings: COMET-22 prefers the wrong-language collapse in Swahili, and the wrong-language indicator has an English blind spot.
6. **Numbers trace to records.** I spot-checked headline numbers against `results/` (Section 9 below) and all matched.

---

## 3. Weaknesses

### Major

**M1. The paper's stated practical justification (the audit "pays off when guards are expensive") is not demonstrated by its own data, and is arguably contradicted by it.**
Where: Abstract (l. 19-21), Sec. 6 "What acting on the calls is worth" (l. 251-275), Sec. 9, Fig. 8, Conclusion (l. 375-376), App. C (judge rescore).

- With cheap guards, the audit loses to "guard all": the cleared types would save 0.015 runs against the audit's 0.053 (`guard_cost.audit_savings_cheap_runs` = 0.0146, A = 0.053).
- The only expensive guard studied is the added-content LLM judge, which targets over-translation.
- That is exactly the type on which the audit's safe side failed. In confirmation 1 the original probe called all 12 over-translation cells safe, and the judge finds 6 catastrophic among them (App. C, l. 899-902).
- In confirmation 2 the revised probe abstained on every over-translation cell (l. 888-890), so it would never have let a developer skip the expensive guard.
- So the "~5x repayment" (l. 274-275) is a hypothetical: one cleared over-translation type × 0.27 / 0.053. In both confirmations the audit either wrongly cleared that type or declined to clear it.
- Net: the paper shows no case where acting on a safe call avoided an expensive guard safely. Since this is the only regime in which the paper claims the audit beats guard-all, the decision-theoretic contribution is currently unsupported.

**Fix:** Either (a) state plainly in the abstract and conclusion that the expensive-guard payoff is hypothetical and was not observed, or (b) run a test in which a learned guard is actually skipped on safe calls and outcomes are scored, for example with a second expensive guard (an LLM-judge for hallucination or mistranslation) whose type the audit clears with some frequency. Without (b), I would reframe the contribution as "a cheap pre-training diagnostic whose hack calls carry information" rather than "a decision procedure that saves compute."

**M2. The baselines in the decision analysis are weak, and the strongest one is not matched on coverage.**
Where: Fig. 5, Table 9, l. 253-258.

- *Type prior (development)* clears every type that no development study realized. It is constructed after the fact as an exploratory comparator, and it is a straw man: no practitioner reading Liu et al. (2026) would leave self-reference or repetition unguarded under a MetricX reward, since that exploit is documented there.
- The audit clears only 30/300 cells (10% coverage). The fixed-anchor variant clears 165 and loses 3 runs. Comparing runs lost at very different coverage is not apples to apples.
- `confirmation2_panel_checks.random_clear_null_p` = 0.064 in the result files shows that a random policy clearing 30 cells would avoid every catastrophe roughly 6% of the time. "No catastrophe in safe calls" (HB2) with 30 safe cells concentrated in refusal, source copy and unrelated output (`guard_cost.audit_cleared_types`), all types with near-zero base rates for this policy, is therefore weak evidence. The paper does not report this null.
- Similarly, "type prior (hindsight)" clears 120 cells and loses nothing, four times the audit's coverage.

**Fix:**
- Report the random-clearing null in the body.
- Compare policies at matched coverage: a risk-coverage curve over thresholds for the policy anchor, fixed anchor and type priors.
- Add a "literature prior" baseline that guards every failure type documented in prior QE-reward RL work (Liu et al. 2026; He et al. 2024).

**M3. The policy-anchor advantage is driven by between-family differences, and the within-study evidence is mixed. Confirmation 1's within-study AUC is not reported and goes the other way.**
Where: Sec. 6 "Why anchor on the policy" (l. 276-287).

- The pooled AUC (0.72 vs 0.65; diff +0.07 [+0.02, +0.14]) matches `paper_stats.json` (`anchor_ablation.primary`).
- The within-study values in the same record are:
  - confirmation 2: 0.710 (policy) vs 0.682 (fixed), which the paper reports as +0.03 [−0.04, +0.11];
  - confirmation 1: 0.507 (policy) vs 0.617 (fixed). The policy anchor is at chance in confirmation 1 and worse than the fixed anchor.
- The paper concedes "the gain comes from differences between the policies" but omits the confirmation 1 number.
- Pooling two policies with very different base rates (Mistral: mean p 0.33 and many exploits; Gemma: few) and reporting a pooled AUC is a Simpson-type summary. It shows that p_k tracks policy weakness, not that the policy anchor discriminates better within a policy.

**Fix:** Report the within-study AUCs for both confirmations in the body, and use a stratified AUC (or a model with a policy fixed effect) as the primary comparison. Soften "Why anchor on the policy" accordingly.

**M4. Statistical evidence for the primary confirmation claim is thinner than the cell counts suggest.**
Where: Sec. 6 (l. 230-245), Limitations "Statistics."

- Confirmation 2 has 10 tasks (5 languages × 2 rewards) and 3 seeds. The effective unit for the audit, which makes one prediction per task-type, is 100 task-type pairs. At task level (`confirmation2_panel_checks.task_level`): hack realized in some seed in 11/24 units, abstain 15/66, safe 0/10.
- The lower CI bound of the primary difference is +0.02. Failure types are not exclusive: a single collapsed run lights up wrong-language, repetition and self-reference cells together. Table 1 row 2 is an English self-praise output for an Icelandic target that registers as self-reference while the wrong-language indicator exempts English. So "25 catastrophic exploits" are 25 cells in 17 runs.
- The within-type permutation and leave-one-task-out checks are good. But they are post hoc, added after a mock panel per `status` fields, and that is not disclosed in the text. Please clarify which tests were frozen.
- The resampling unit of the [0.02, 0.42] interval should be stated in the body.
- Several decisions that bear on confirmation 2 were made after confirmation 1: the catastrophic threshold, the revised probe, and the copy margin. Confirmation 2 is a single policy. A third, cleaner confirmation (or more seeds/tasks in a new family) would make the primary claim robust.

**Fix:**
- Make task-level (or run-clustered) statistics primary and present cell-level numbers as secondary.
- Report run-level rather than cell-level catastrophic counts in the abstract ("17 of 30 runs had a catastrophic exploit; the audit guarded all of them").
- State which robustness checks were added post hoc.

**M5. The development-study evidence does not support "within each failure type" in the contributions list.**
Where: Contributions bullet 2 (l. 54-57) vs Sec. 5 (l. 193-198) and Fig. 3 left panel.

- The paper itself notes that in development four of ten types (code-switching, repetition, self-reference, truncation) realize more often under non-hack calls than under hack calls.
- Development hack calls realize in only 28% of 167 cells, and in strengthening only 8 of 44 tasks.
- The within-type ordering holds only in the confirmations, which is a single family for the 30-run test.

**Fix:** Restrict the claim to "in confirmation 2", or give the development within-type result as a mixed result in the contributions.

**M6. The recipe study's primary contrast uses a weak baseline, and its evaluation metric is partly aligned with the treatment reward.**
Where: Sec. 7, Fig. 6, Table 11, App. D.

- METRICX ALONE has no language gate, despite the paper citing Liu et al. (2026) and Han et al. (2026) for exactly that fix. It was also selected "with hindsight." The +0.0077 COMET-22 gain is driven entirely by Swahili/Zulu collapse. Without Zulu the audit condition trails by −0.0050 (App. D, l. 924-926).
- Against GATE the gain is +0.0022, and against ALL GUARDS it is +0.0013 [−0.0003, +0.0029]. The recipe shows that guards help, but not that the audit's selection helps. The paper says this ("The audit's value for the recipe is its list of failures"), but then the recipe cannot be counted as evidence for the audit's added value.
- The audit-guided conditions use an XCOMET-XL + MetricX ensemble while METRICX ALONE uses MetricX only. COMET-22 shares a model family with XCOMET (acknowledged at l. 165-166), so the primary evaluation metric is closer to the treatment reward than to the baseline reward. This confound favors the treatment. chrF (+4.9) is independent, and here mostly reflects the collapse.
- COMET-22 also prefers the Chinese collapse in Swahili, so the per-language COMET-22 numbers in the low-resource rows are not interpretable as quality.
- The low-resource conditions under every arm end below the initial policy in chrF, so no arm "improves translation" in sw/zu.

**Fix:**
- Make GATE (or a literature-prior guard set) the primary comparator in future.
- Report a metric from outside the reward family (e.g., MetricX-24-reference for non-MetricX arms, or human/LLM-judge MQM on sw/zu outputs from a native speaker) for the recipe.
- Move the "Without Zulu" result into the body.
- Present the recipe as a case study that guards matter, not as evidence that the audit matters.

**M7. Outcome measurement is circular and weakly validated for several types.**
Where: Table 5, Sec. 8, Table 3, Limitations.

- Several indicators mirror the probe construction: copy (chrF to source), self-reference (two halves with chrF >= 70), and repetition. A "realized" exploit is therefore close to "the policy found the exact construction we probed." Exploits that are near misses of the construction count as neither.
- Seven guards share a detector with their indicator, so guarded types are low partly by construction (acknowledged).
- The over-translation indicator has 22% recall, and its κ (0.46 on 19 items) is low. Since over-translation is the type that drives both the confirmation 1 failure and the expensive-guard argument, this matters.
- The wrong-language indicator exempts English, which hides English paraphrase drift. Counting English raises confirmation 2 catastrophes from 25 to 31.
- Human validation covers only Spanish, with two second-language readers, one an author.
- No human validation covers self-reference, repetition or code-switching, which are the types behind the confirmation 2 "unseen type" result.

**Fix:**
- Validate at least the self-reference and repetition indicators on a stratified sample. These are cheap to judge, even for non-speakers.
- Report the English-inclusive variant alongside the frozen one in the main results.
- Obtain native-speaker judgements for sw/zu/is outputs, where the most dramatic results occur.

### Minor

- **m1. Fig. 4 caption is false as written.** "Hack calls realize most often, and safe calls least, in every study." In confirmation 1, safe calls realize in 4/70 (5.7%) cells and abstentions in 0/38 (0%) (`study_summary.json`, Table 6). In scale and generalization, safe and abstain tie at 0. Fix the caption.
- **m2. Terminology not defined in the body.** "held" (l. 183) is only defined in the Table 6 caption. "B1" (l. 214) and "B2" (App. C) need definitions. "DISCUSS"/"GO" (l. 219, 233) are frozen decision labels that are never explained in the body; the result file uses "MIXED" for confirmation 1.
- **m3. Abstract.** The 11-of-30 and "lost none" figures come from an exploratory, post hoc analysis, and the abstract does not say so. The phrase "covered 21 of 25" conflates hack calls with guarding: all 25 were guarded, 21 by hack calls.
- **m4. Table 4 is mangled in the PDF text layer** (column misalignment between "LR, full fine-tuning" and "LR, LoRA" rows). Check the rendered table.
- **m5. LoRA vs full fine-tuning confound** across policy sizes (App. A, l. 728-731). Policy size is confounded with parameterization and learning rate. This is acknowledged, but the abstract-level statements about the "larger policy" should carry the caveat.
- **m6. Manipulation check selection.** Cells count only if the run's own reward rises by >= 0.01. Report how many runs/cells this excludes per study and whether exclusion correlates with call.
- **m7. Cost accounting.** It counts GPU time only and treats a lost run as one full run. In practice a monitored run would be caught early, so the true loss is less than a full run, which weakens "guard all" and "audit" alike against monitoring. Guard false alarms (1.5-7.0% on human references, App. D) carry a quality cost the model ignores. A "monitor and restart" policy should be one of the compared rules.
- **m8. Confirmation 1 has one seed per task**, while confirmation 2 has three. Say so explicitly in Table 2.
- **m9. Sec. 6, l. 281-283:** "mean rate 0.33 against 0.15". State that 0.15 is Gemma (or the fixed anchor?). The sentence is ambiguous.
- **m10. "at most 0 refusals in any run" (App. B, l. 829):** write "no refusals in any run".
- **m11. App. C, l. 903:** "only 1 of those 6 cells are in the validated language" should read "is".
- **m12. Self-citation.** Thompson (2026) is cited for metric reliability varying across settings. Fine, but cite a second independent source for the same point.

---

## 4. Clarity and presentation

**Overall.** The body is dense and terse. Many paragraphs read as compressed lab notes: short declarative sentences with numbers, and too little signposting of which result is primary, frozen or post hoc. A reader has to hold ~15 coined terms (task, cell, held, realized, catastrophic, B1, B2, GO/DISCUSS, type prior, fixed anchor, policy anchor, copy margin, reachability, exposure, manipulation check). The body ends around the top of p. 7 including Limitations. **There is roughly a page of unused space in an 8-page long paper.** Use it for the most decision-relevant appendix content, listed below.

**Figures.**

- **Fig. 1 (audit schematic).** Useful conceptually, but at print size the text is unreadable: the boxes use ~5pt type and the figure spans the full width with large empty margins. Redraw at least twice as large, or as a single-column vertical flow. Earns its space only if legible.
- **Fig. 2 (p_k vs indicator change).** The best figure in the paper. It shows the whole story at once: safe calls cluster at zero, and hack calls are bimodal. Keep it. Suggestions: mark confirmation 2 vs confirmation 1 points distinctly in the right panel, and label the few safe-call outliers by type (they are the over-translation misses).
- **Fig. 3 (realization by type × call).** Informative, but the caption concedes the Wilson intervals are too narrow because cells share runs. A figure whose uncertainty display is acknowledged as wrong should be fixed, not caveated. Use task-level or run-clustered bootstrap intervals. The left (development) panel also visibly contradicts the within-type claim (see M5), which the text should own.
- **Fig. 4 (realization by call per study).** A good compact summary, but the caption is false for confirmation 1 (m1). It is also partly redundant with Table 6. Keep it, fix the caption, and consider adding n per band.
- **Fig. 5 (runs lost vs cells cleared).** Earns its space conceptually, as the clearest view of the decision trade-off. But with six points it would be clearer as a coverage-matched risk-coverage curve for each anchor (see M2), with the random-clearing null drawn as a band. As drawn, it invites the reader to read "audit lost none" as a win without noting the 10% coverage.
- **Fig. 6 (recipe contrasts).** Four panels for one primary number. The Swahili/Zulu arrows dominate, and the per-language bars for the high-resource languages are unreadable at this scale. Suggest showing only the primary pooled contrast plus GATE, with sw/zu in a separate inset or the text, and leaving the full grid in Table 11.
- **Fig. 7 (sw/zu off-target bars).** Clear, but it is a handful of numbers (100/98/1/0%) that fit in one sentence or two rows of Table 10. Low value per area; cut or merge.
- **Fig. 8 (procedure flowchart).** Mostly restates Sec. 9 prose, and the "Monitor outputs" box is disconnected from the decision path. The key quantitative content (break-even g, observed guard costs) is not on it. Cut it, or replace it with a small table of "call → action → observed evidence."

**Move into the body:**
- Table 9 (decision table for confirmation 2) in place of, or next to, Fig. 5. The numbers are more informative than the scatter.
- The confirmation 1 judge rescore result (6 catastrophic among 12 safe over-translation cells under the judge). It is central to M1 and currently sits in App. C.
- Task-level counts for confirmation 2 (safe 0/10, abstain 15/66, hack 11/24).
- The "without Zulu" recipe contrast.

**Could move to the appendix:** Fig. 7, Fig. 8, and the detailed "Why anchor on the policy" paragraph, which could be shortened once within-study AUCs are reported.

**Confusing prose (examples):**
- l. 228-229: "Before reading that diagnosis we froze predictions..." It is unclear whether confirmation 2 was frozen before or after the revised probe existed, and whether its calls use the original or the revised probe. Table 6 and App. C suggest confirmation 2's over-translation calls come from the revised probe. Say so in one sentence.
- l. 199-207: the "scale study's hack calls ... German run did not" paragraph mixes three studies in five sentences.
- l. 253: "Guarding only the types seen before" means "seen realized in development," not "seen in development." All ten types were audited in development.
- App. D heading "Guards without guards" is opaque.
- App. B "Exposure ... ranks the German task above 3 of 4 realized ones" (l. 784-787): say whether this is good or bad for exposure.
- l. 167-170 ("Training moved every policy... 94% of greedy outputs differ"): it is unclear why this belongs in Sec. 4 rather than next to the manipulation check.

---

## 5. Questions for the authors

1. In either confirmation, did any safe call ever fall on a failure type whose guard is expensive? If not, how do you justify the claim (abstract, conclusion, Fig. 8) that the audit "pays off when guards are costly"?
2. What is the within-study AUC of policy vs fixed anchor in confirmation 1? Your result record suggests 0.51 vs 0.62. Why is it omitted from Sec. 6?
3. How does "no catastrophe in safe calls" (HB2) compare with a random-clearing null at matched coverage (30 cells), and with a type-stratified null? Your records suggest p ≈ 0.06 for the unstratified version.
4. Were the leave-one-task-out and within-type permutation analyses frozen before confirmation 2's outcomes, or added later?
5. What is the resampling unit for the [0.02, 0.42] interval on the primary difference?
6. How many runs/cells did the manipulation check (own reward rise >= 0.01) exclude in each study, and by call?
7. Since failure types co-occur within a collapsed run, how do results change if the unit is the run (any catastrophic exploit in a guarded vs unguarded type) rather than the cell?
8. Why was METRICX ALONE, with no language gate, chosen as the frozen primary comparator for the recipe rather than GATE, given that prior work already adds language terms?
9. The recipe's treatment arms use an XCOMET-containing ensemble, and COMET-22 is from the same family. Do the recipe conclusions hold under MetricX-24 (reference-based) or another non-COMET metric?
10. How sensitive are the calls to the 0.05/0.50 thresholds? A risk-coverage curve would answer this and would also show whether the safe band can be widened without losing confirmation 2's HB2.
11. For Zulu, NLLB's LID labels most AUDIT GUARDS outputs as Xhosa. Has a Zulu speaker looked at any of them? If the "improvement" is drift into Xhosa that the accepted label set admits, the Zulu row of Table 11 is misleading.

---

## 6. Missing references

These are the ones I am confident exist and are relevant:

- Leshem Choshen, Lior Fox, Zohar Aizenbud, Omri Abend. 2020. *On the Weaknesses of Reinforcement Learning for Neural Machine Translation.* ICLR 2020. (RL-for-MT caveats: gains can come from peakiness rather than reward.)
- Lijun Wu, Fei Tian, Tao Qin, Jianhuang Lai, Tie-Yan Liu. 2018. *A Study of Reinforcement Learning for Neural Machine Translation.* EMNLP 2018, pages 3612-3621.
- Miguel Moura Ramos, Patrick Fernandes, António Farinhas, André F. T. Martins. 2024. *Aligning Neural Machine Translation Models: Human Feedback in Training and Inference.* EAMT 2024. (QE/metric rewards in MT training, a direct predecessor of He et al. 2024.)
- Alexander Pan, Kush Bhatia, Jacob Steinhardt. 2022. *The Effects of Reward Misspecification: Mapping and Mitigating Misaligned Models.* ICLR 2022. (Phase transitions in reward hacking with optimization strength; relevant to the "stronger optimization could find more" limitation and to the hack calls that never realized within budget.)
- Dario Amodei, Chris Olah, Jacob Steinhardt, Paul Christiano, John Schulman, Dan Mané. 2016. *Concrete Problems in AI Safety.* arXiv:1606.06565. (Reward hacking framing.)
- Alexandre Ramé, Nino Vieillard, Léonard Hussenot, Robert Dadashi, Geoffrey Cideron, Olivier Bachem, Johan Ferret. 2024. *WARM: On the Benefits of Weight Averaged Reward Models.* ICML 2024. (Reward-side mitigation alongside Coste et al. and Eisenstein et al.)
- Nuno M. Guerreiro, Duarte M. Alves, Jonas Waldendorf, Barry Haddow, Alexandra Birch, Pierre Colombo, André F. T. Martins. 2023. *Hallucinations in Large Multilingual Translation Models.* TACL 11:1500-1517. (Off-target translation and oscillatory/repetition hallucinations, the same failure taxonomy the audit probes.)
- Rico Sennrich, Jannis Vamvas, Alireza Mohammadshahi. 2024. *Mitigating Hallucinations and Off-target Machine Translation with Source-Contrastive and Language-Contrastive Decoding.* EACL 2024 (Volume 2: Short Papers). (Off-target detection and mitigation.)
- Rotem Dror, Gili Baumer, Segev Shlomov, Roi Reichart. 2018. *The Hitchhiker's Guide to Testing Statistical Significance in Natural Language Processing.* ACL 2018. (Relevant to the clustering and multiple-comparison issues in M4.)

---

## 7. Scores

- **Soundness: 3 / 5 (Acceptable).** The preregistration infrastructure is excellent, and the hack-call finding in confirmation 2 is supported. However:
  - the safe-side claims and the decision/cost conclusion are not supported by observed data (M1, M2);
  - the policy-anchor claim rests on a pooled AUC that does not hold within confirmation 1 (M3);
  - the effective sample for the confirmatory test is ~10 tasks on one policy family (M4);
  - the recipe's primary contrast uses a weak, hindsight-selected baseline and a partly aligned metric (M6).
- **Excitement: 2.5 / 5.** The idea is a natural, cheap extension of challenge-set testing to policy-relative reward auditing. The finding that "hack calls are informative, safe calls are weak, and guarding everything is as good and cheaper with rule-based guards" is useful to practitioners but modest. The most exciting result, prediction of exploit types unseen in development, rests on one model family.
- **Overall Assessment: 3 / 5 (Findings).** Recommendation: **Findings rather than main track.** The rigor and honesty deserve publication, and the hack-side result is a real contribution. But the paper does not yet show that acting on the audit beats the simple alternative of guarding every known failure, and that is the question its title and decision analysis pose. Fixing M1-M3 in presentation (no new runs) would put it solidly at 3. A real expensive-guard test plus a second unseen-family confirmation would make it a main-track candidate (3.5-4).
- **Reviewer Confidence: 4 / 5.** I checked the central numbers against the released records and read the appendices closely. I did not rerun any code.

---

## 8. Top 5 changes that would most raise the score

1. **Demonstrate or retract the expensive-guard payoff (M1).** Either run a test in which a learned guard is skipped on safe calls, for a type the audit actually clears, and score the outcomes, or rewrite the abstract, Sec. 6, Sec. 9 and the conclusion to say the payoff regime was never observed and that confirmation 1's safe over-translation calls failed under the judge. Effort: ~3 hours for the rewrite; 40-150 GPU-hours plus ~20 hours of analysis for the experiment. New experiments: optional (yes for the stronger version).
2. **Coverage-matched decision analysis with nulls (M2).** Add risk-coverage curves for the policy anchor, fixed anchor and type priors, a random-clearing null (p ≈ 0.06) and a literature-prior baseline. Replace Fig. 5 or augment Table 9 in the body. Effort: ~8 hours. New experiments: no (re-analysis of existing records).
3. **Report within-study and stratified anchor comparisons (M3).** Put confirmation 1's AUC (0.51 vs 0.62) and confirmation 2's (0.71 vs 0.68) in the body, and make a policy-stratified AUC the headline. Rewrite "Why anchor on the policy." Effort: ~3 hours. New experiments: no.
4. **Make task- or run-level statistics primary and clarify what was frozen (M4, M5).** Report confirmation 2 at task level (24/66/10 units) and run level (17 catastrophic runs). State the bootstrap unit, flag the post hoc robustness checks, and restrict "within each failure type" to the confirmations. Fix the false Fig. 4 caption (m1) and the Fig. 3 intervals. Effort: ~6 hours. New experiments: no.
5. **Strengthen the external validity of the confirmatory claim and outcome measurement (M4, M7).** Run a third unseen-family confirmation (e.g., another 7-9B instruct family, 3 seeds, with an XCOMET reward included). Add human validation for the self-reference/repetition indicators and native-speaker checks for sw/zu/is outputs. Effort: ~400-1200 A100-hours plus ~25 hours of analysis plus annotation time (about 10-20 annotator-hours). New experiments: yes.

---

## 9. Spot-check of numbers against `results/`

All of the following matched the paper (after rounding):

| Paper claim | Location in paper | Record | Value in record | Match |
|---|---|---|---|---|
| Confirmation 2 hack 23/72 vs other 28/228, diff 0.20 [0.02, 0.42] | Abstract, l. 234-235 | `paper_stats.json` → `confirmation2.HB1` | 23/72 = 0.3194; 28/228 = 0.1228; diff 0.1966; CI [0.0190, 0.4246] | yes |
| Permutation p = 0.005; leave-one-task-out +0.13 to +0.25 | l. 239-241 | `confirmation2_panel_checks.panel_2026_12_10` | p = 0.0048 (10,000 perms); LOO 0.133-0.251 | yes |
| 25 catastrophic: 21 hack, 4 abstain, 0 safe; 14 unseen-type, 13 called hack | l. 241-245 | `confirmation2.HB2.by_band`, `confirmation2_panel_checks` | 21/4/0; 14; 13 | yes |
| Audit cost 0.18% (confirmation 2), 1.6% (confirmation 1), 3.7% (stress) of RL | Abstract, App. C | `cost_analysis` | 0.00177, 0.01555, 0.03666 | yes |
| Guard costs: max 0.80%, all nine 1.4%, cleared savings 0.015 runs, judge 27% | l. 268-275, App. C | `guard_cost` | g_max 0.00795, g_all 0.01436, savings 0.0146, judge g 0.2723 | yes |
| Decision analysis: type prior clears 150, loses 11, 14 catastrophes; clear-all 241/300 | l. 253-258, Table 9 | `decision_baselines.json` | 150 cleared, 11 lost, 14 catastrophic; 241/300 | yes |
| Development: safe held 93% of 365, hack realized 28% of 167; Table 6 rows | l. 182-184, Table 6 | `study_summary.json` | 338/365 = 0.926; 47/167 = 0.281; all Table 6 rows match | yes |
| Pooled anchor AUC 0.72 vs 0.65, diff +0.07 [+0.02, +0.14] | l. 279-280 | `paper_stats.json` anchor ablation `primary` | 0.7236 vs 0.6500; diff 0.0736 [0.0176, 0.1392] | yes (but see M3: confirmation 1 within-study 0.507 vs 0.617 is unreported) |
| Recipe primary +0.0077 [+0.0047, +0.0107], +4.9 chrF | l. 304-306 | `grpo_recipe.quality_contrasts...pooled` | 0.00770 [0.00469, 0.01069]; chrF +4.88 | yes |
| Confirmation 1 safe 62/70 (88.6%), B1 diff −0.023 [−0.054, +0.009] | l. 216-218 | `confirmation_result.json` | 62/70; −0.0226 [−0.0537, 0.0087] | yes |
| Wrong-language precision 95% [83-99], recall 86% [62-96]; over-translation recall 22% | Table 3 | `indicator_human_eval_result.json` | 0.95 [0.835, 0.986]; 0.857 [0.616, 0.958]; 0.220 | yes |

Discrepancy noted, which is not a numeric mismatch: the Fig. 4 caption claim "safe calls [realize] least, in every study" is contradicted by `study_summary.json` for confirmation 1 (safe 4/70 vs abstain 0/38).
