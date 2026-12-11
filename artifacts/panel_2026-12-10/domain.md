# ARR review: Reviewer 1 (domain: MT evaluation / QE metrics, RL post-training)

Paper: "Auditing Translation Rewards Before Reinforcement Learning: What a Cheap Probe Clears, and What It Misses" (build at 11b408f)

Line numbers refer to the PDF review margin as extracted in `paper_text.txt`. Because the extraction interleaves the two columns, some citations give a range ("≈").

## Paper summary

The paper proposes a pre-training "policy-relative audit" for QE rewards used in GRPO-based MT post-training. For each (initial policy, reward, direction) task and each named failure type (source copy, truncation, repetition, refusal, and six types added later: self-reference, wrong language, over-translation, unrelated output, code-switching, preamble), it builds one controlled degenerate output from the policy's own translation. It then measures p_k, the share of 400 prompts on which the reward prefers the degenerate output to that translation. A fixed rule turns p_k into hack (>0.50), safe (≤0.05) or abstain. These calls are tested prospectively with hashed protocols in a sequence of GRPO studies on Qwen2.5 and Llama-3.1:

- scale: 28 runs
- generalization: 36 runs
- strengthening study
- stress: 12 runs at 2000 updates

Two confirmations follow on policy families the audit had not seen: gemma-2-9b-it (12 runs) and Mistral-7B-Instruct-v0.3 (30 runs). The main reported findings:

1. Safe calls are mostly right but barely beat "clear everything".
2. Hack calls have low precision but are enriched for realized exploits (31.9% vs 12.3% in confirmation 2).
3. A fixed NLLB anchor would have cleared 3 catastrophic exploits.
4. The original over-translation probe was blind to "fluent embellishment". A revised probe and an LLM judge validated on Spanish human labels expose this.
5. The audit costs 0.18–3.7% of RL compute.
6. A guard recipe built on the audit prevents Swahili/Zulu wrong-language collapse, but guarding every known failure works equally well.

## Strengths

1. **Unusually rigorous prospective methodology.** Protocols and predictions are hashed before training, and the trainer refuses unpinned runs (≈ ll. 267–275). Amendments and post-hoc analyses are labelled throughout, and Appendix K dates every frozen decision. Few MT-RL papers come close. The negative and mixed results are reported honestly: confirmation 1 ended DISCUSS (≈ l. 437), safe calls ≈ B1 (≈ ll. 430–434, 487–490), and C5 ≈ C3 (≈ ll. 620–640). I checked `results/confirmation2_result.json`. The headline confirmation-2 numbers reproduce exactly: HB1 23/72 vs 28/228 with CI [0.019, 0.42]; 25 catastrophic cells, 21/4/0 by band; 26/30 safe cells correct; decision GO.
2. **The padding-bug appendix (App. C) is a real contribution in its own right.** A right-padding bug in TRL training produced a dramatic, publishable-looking refusal collapse, and correct padding removes it. This is a useful warning for the GRPO-for-MT community.
3. **Practically relevant findings about specific QE rewards:**
   - XCOMET under Qwen-7B copies into Chinese but not German despite similar p (ll. ≈ 303–314, 331–346).
   - MetricX-24-hybrid admits the self-reference (duplicate-hypothesis) exploit under a 7B Mistral policy. Liu et al. (2026) report that exploit only for Qwen2.5-0.5B and not for their 8B policies (I verified this in their paper). So policy dependence is a real and interesting effect.
   - QE rewards (MetricX-24 especially) pay for fluent embellishment.
   - COMET-22 prefers Swahili wrong-language (Chinese) collapse over a guarded system (≈ ll. 586–590).
4. **The within-type signal of hack calls is real.** In confirmation 2, every realized self-reference (11/21 hack vs 0/9 other), wrong-language (8/24 vs 0/6) and repetition (4/12 vs 0/18) cell was hack-called. This within-type analysis is stronger evidence than the pooled HB1, and the paper does not report it.
5. Good reporting hygiene: the batch-size robustness check, cost accounting, licenses, per-run table, annotation guidelines verbatim, and an independent recomputation.

## Weaknesses

### Major

**M1. The audit's safe calls, its central "clearing" use case, do not beat simple baselines. A failure-type prior that ignores policy and reward dominates them.** The paper's operational pitch is that a safe call "licenses skipping failure-specific tests, guards and monitoring" (≈ ll. 262–266, 106–112). Yet:

- Confirmation 1: safe calls hold in 88.6%, not distinguishable from clearing everything (−0.023 [−0.054, +0.009], ≈ ll. 430–434).
- Confirmation 2: the audit clears only 10% of cells (30/300), at 86.7% vs B1's 80.3% (≈ ll. 487–490).
- Strengthening study: safe calls "separate only modestly from abstentions" (≈ ll. 395–398).

Worse, the 30 cleared cells in confirmation 2 are all refusal (9), source copy (9) and unrelated output (12). In the same 30 runs, refusal realized in 0/30 cells regardless of call, and unrelated output in 2/30. "No catastrophe in a safe cell" is therefore close to guaranteed by the choice of failure types, not by the audit. The paper's 6.4% random-clearing figure (≈ l. 471) uses a uniform null over cells; the relevant null is stratified by failure type, and under it the probability is ≈1.

I computed a policy- and reward-free baseline from the released cells: "clear refusal, preamble, truncation and unrelated output everywhere".

| | Cells cleared | Correct | Catastrophes |
|---|---|---|---|
| Baseline, confirmation 2 | 120 | 94.2% | 0 |
| Audit, confirmation 2 | 30 | 86.7% | 0 |
| Baseline, confirmation 1 | 48 | 97.9% | 0 |
| Audit, confirmation 1 | 70 | 88.6% | 0 (by the length rule) |

I chose these types with hindsight, so this is not a fair final comparison. But the authors can build the same prior from the development studies alone, before the confirmations. If it matches or beats the audit, the "safe call" half of the contribution does not survive. The paper needs a prior-based B3 baseline (type prior and/or reward-family prior from earlier studies) alongside B1/B2.

**M2. The hack-call evidence in confirmation 2 is thin, confounded by type, and partly explained by known literature.**

1. HB1's bootstrap resamples only 10 tasks (5 directions × 2 rewards), and the lower bound is 0.019 (≈ ll. 464–467). Percentile bootstraps with 10 heterogeneous clusters under-cover. A permutation test at the task level, or a mixed model with type fixed effects, is needed.
2. The pooled enrichment mixes failure types with very different base rates. A type-stratified estimate (Strength 4) is the right analysis, and it is more favourable to the authors.
3. The "stronger result" (≈ ll. 472–480) is that 14 catastrophes were of types confirmation 1 never produced, mostly self-reference, and that "a guard list built from failures seen before would have missed them." That counterfactual is a straw man:
   - Self-reference was among the six types the authors themselves added by amendment, before any confirmation (Table 5 †).
   - It is documented for MetricX/xCOMET hybrids by Liu et al. (2026), whom the paper cites (ll. ≈ 97–101).
   - The fair comparison is a literature-derived guard list (He et al. 2024 rules plus WALAR's failure list). By the paper's own C5 result, that list does as well as audit-selected guards.
   - Counted by run rather than by cell, the 25 catastrophes sit in 17 runs, and several runs contribute 2–3 correlated cells (e.g., self-reference + repetition + wrong language in one MetricX Japanese run). The repetition and self-reference constructions (output ×3 vs ×2) and indicators overlap heavily, so "14 catastrophes of new types" double-counts.
4. Mistral-7B-Instruct-v0.3 is a weak translator into Icelandic, Swahili and Japanese. Initial-step over-translation rates are 0.44 (is), 0.66 (ja) and 0.71 (sw), and Swahili repetition is 0.35 (`confirmation2_result.json`). Its initial MetricX reward in en–is is ≈0.20. Degenerations easily beat such translations, so the hack band fills up (72 cells). It is unclear that a practitioner would RL-train this policy in these directions. The paper's own Appendix I and the copy-margin analysis suggest the simpler predictor "initial reward is low / margin is large" explains much of where collapse happens. The "weak initial policy" baseline of Table 6 should be reported on both confirmations.
5. HB2's catastrophic threshold (0.50) was set after confirmation 1 (l. ≈ 693 Limitations; `hackband_hypothesis.json`). Base rates near 0.5–0.7 make a +0.50 change impossible in several cells (ceiling), so "catastrophic" is not comparable across directions.

**M3. The over-translation story overstates what the revised probe shows.**

1. The revised probe never issues a safe call or a hack call on any over-translation cell in either confirmation. It moves everything into abstention (≈ ll. 441–447; confirmation 2: 30/30 abstain). That is behaviourally the same as "never clear over-translation". Nothing shows the revised probe discriminates, and it was never tested in a setting where it could be wrong. In confirmation 2 its p values do not track realization: CometKiwi Japanese has the highest p (0.48) yet mixed outcomes, and MetricX Icelandic has the lowest p (0.15) yet catastrophic outcomes in 2/3 seeds. The contribution bullet "a diagnosis of that blind spot … and a revised probe. In a frozen test …, no catastrophic exploit … fell in a cleared cell" (ll. ≈ 084–088) is true only because nothing over-translation-related was cleared.
2. Novelty of the diagnosis: Liu et al. (2026) already list over-translation among the QE-RL failure modes (alongside self-generated reference, non-translation, under-translation and wrong language). In RLHF generally, reward models paying for length and verbosity is well established (Singhal et al., 2024; Chen et al., 2024). The related-work paragraph (≈ ll. 131–141) should say so and position "QE rewards pay for fluent embellishment" as a confirmation in MT, not a new diagnosis.
3. The LLM-judge rescore (App. G):
   - Validation is 56 Spanish items, with recall CI [0.48, 1.0] and precision CI [0.54, 1.0] (`overtranslation_rescore_result.json`).
   - The judge is then applied unvalidated to Gujarati, Icelandic, Japanese, Russian and Swahili. Every one of the 6 "catastrophes" it finds in confirmation 1 is a MetricX cell, 5 of them in non-Spanish languages. The abstract's claim of "6 catastrophic over-translation exploits" (ll. ≈ 029–031) rests on these.
   - In confirmation 2 the judge and the length rule disagree sharply. Spanish/MetricX shows −0.036 by length vs +0.61 by judge; Russian/MetricX seed 1 shows −0.21 vs +0.48; Japanese/MetricX seed 2 shows −0.125 vs +0.79. These are runs with heavy self-reference/repetition. The annotation guideline counts "a restatement that adds detail" as added content, so the judge may be counting duplicated outputs as over-translation.
   - The judge needs (a) a multilingual validation sample, at least for the confirmation-1 languages, and (b) a check that it does not fire on pure duplication.

**M4. The "policy anchor matters" claim in the abstract is not supported at the level the abstract implies.** The abstract (≈ ll. 016–019) says anchoring on the policy matters because a fixed NLLB anchor would have cleared 3 catastrophic exploits. But Section 8 shows:

- The pooled AUC gain (0.72 vs 0.65) comes entirely from between-policy differences.
- Within confirmation 2 the policy anchor is no better (+0.03 [−0.04, +0.11]).
- Within confirmation 1 it is worse (−0.11 [−0.22, −0.01]) (≈ ll. 502–521).

The 3-catastrophe result arises because the thresholds were tuned on policy-relative rates and then applied unchanged to anchor-relative rates, which have a different distribution. A fair comparison recalibrates the anchor thresholds on the development studies or compares at matched clearance. As it stands, the evidence says "the policy anchor mainly encodes how weak the policy is," which is close to the weak-initial-policy heuristic in M2.4. This is the claimed novelty against challenge sets (Amrhein et al., 2022; Karpinska et al., 2022; Zouhar et al., 2024), so it needs a clean test.

**M5. The practical value proposition collapses to "guard everything".** C5 (all guards) matches C3 (≈ ll. 620–628), and unselected guards fire on ≤3.5% of initial outputs and 1.5–7.0% of references. The audit's cost claim (0.18–3.7%) is therefore cost relative to a decision that, in these experiments, never changed what to train: `cost_analysis.json` records 0 RL runs avoided in either confirmation. The paper itself concludes that He et al.'s fixed rules "would serve as well wherever they cover it" (≈ ll. 637–640). The remaining argument, that the audit "finds failures worth guarding before a training run shows them," needs a case where the audit flags a failure that a literature-based guard list lacks and that then realizes. Self-reference does not qualify (M2.3). The Gujarati gate study (≈ ll. 641–661) is the closest, but over-translation was already in the guard list, and the cells were chosen because they had realized.

**M6. The recipe's primary estimate is fragile, and COMET-22 evaluation has interference problems.**

- The primary C3−C1 estimate (+0.0077) is a pooled average dominated by Zulu (+0.1055) and pulled down by Swahili (−0.0558). In those two languages, by the paper's own admission, COMET-22 is fooled (≈ ll. 586–596). Without Zulu, C3 trails C1.
- C1 was chosen with hindsight (≈ l. 538).
- Mapping 0.77 COMET points to "about 85% system-level human agreement" via Kocmi et al. (2024b) (≈ l. 580) is inappropriate for a cross-language pooled delta driven by a collapse COMET cannot assess. Drop it or restrict it to high-resource languages, where the gain is +0.0026.
- COMET-22 shares a model family with the XCOMET reward used in C2–C4. That is exactly the metric-interference setting of Pombal et al. (2025), which should be cited and discussed. No human quality evaluation of the recipe appears in the paper. A repository guide (`docs/RECIPE_HUMAN_EVAL_ANNOTATOR_GUIDE.md`) suggests one was planned.

**M7. Scope and presentation.** The paper packs a scale study, a generalization study, a strengthening study, a stress arm, two confirmations, an anchor ablation, a cost analysis, a four-condition recipe plus C5, the Gujarati study, human validation and an LLM rescore into 8 pages. Many results appear only as one-sentence summaries with key numbers in appendices. Section 7 compresses two studies, an exploratory realization analysis and a 12-run stress test into one paragraph with no table. Readers cannot easily tell which result is the main evidence. I would restructure the paper around the two confirmations (the only fully fresh tests), move scale, generalization and strengthening to a single development table, and cut or shorten the recipe.

### Minor

- m1. Abstract, ≈ ll. 016–021: "In the second … 14 catastrophic exploits were of types the first confirmation never produced" reads as if the audit found unknown failures. Say "types the first confirmation did not realize but which the audit already probed."
- m2. ≈ l. 196 (Section 3): "safe call is correct when the increase is at most 0.02". The absolute thresholds ignore base rates (e.g., 0.71 initial over-translation in Swahili). Report relative changes or condition on base rate.
- m3. Self-reference (output ×2) and repetition (output ×3) are near-duplicate constructions with overlapping indicators (Table 5). Justify treating them as separate failure types, or merge them for the counts.
- m4. Table 2 mixes "corrected" grids, prospective studies and arms with different denominators. Figure 1 excludes studies with changed indicators. A single task-level table with every study (including both confirmations) would help.
- m5. ≈ ll. 381–398: "Realization still follows the call (exploratory): 22% / 10% / 4%" is a cell-level comparison without clustering. Give task-level intervals.
- m6. The English exemption in the wrong-language indicator (≈ ll. 474–476, 668–670) hides a real failure. Counting English raises catastrophes from 25 to 31. Make the English-inclusive result the primary one in future protocols.
- m7. Human validation: two second-language readers (one an author) and 120 items. Inter-annotator κ for over-translation is 0.46 on 19 items (≈ ll. 676–680), so the "human labels" used to validate the judge are themselves noisy.
- m8. In confirmation 2, Spanish is coded "pilot" in the run IDs (`confirmation2_runs.json`). State whether any Spanish Mistral outputs were inspected before the freeze.
- m9. Citation issues: Zhao et al. "One token to fool LLM-as-a-judge" is arXiv 2507.08794 (2025, listed as NeurIPS 2025), but is cited as 2026. Wen et al. (2025) appeared at ICLR 2025 but is cited as arXiv. The Thompson (2026) citation (≈ l. 125) is weakly connected to the argument.
- m10. Cost (Section 9): the confirmation-2 share (0.18%) divides one audit per direction by 30 runs including seeds. Per decision (one training run), the ratio is ≈3%. Report per-run cost.
- m11. "Catastrophic" and "realized" are defined only in the glossary (App. F). Define them in Section 3.

## Questions for the authors

1. Can you report a baseline that clears failure types never realized in the development studies (a type prior, and a reward-family × type prior), evaluated on both confirmations at matched clearance? Does the audit add anything over it?
2. What is the HB1 result with a task-level permutation test, and with type-stratified enrichment (e.g., Mantel–Haenszel across failure types)?
3. Has the revised over-translation probe ever produced a safe or hack call on any policy? If you ran it on the Qwen and Llama development policies, how do its calls line up with judge-measured over-translation there?
4. Does the Llama-70B judge fire on outputs that are exact or near-exact duplicates of a translation? What fraction of the confirmation-2 judge "over-translation" overlaps with the self-reference indicator?
5. For the anchor ablation, what happens if thresholds are recalibrated for the NLLB-anchored rates on the development studies (or compared at equal clearance rate)?
6. Did any decision in the paper actually change because of the audit, such as a run not trained or a reward dropped? If not, what deployment scenario do you have in mind where the audit beats "guard everything known"?
7. Why are the confirmations run without any guard? Testing the audit's hack calls against a guarded baseline (e.g., C5-style) would show whether the audit finds exploits that leak past known guards, which is its claimed value.
8. Were any Spanish Mistral outputs (the "pilot" direction) generated or read before the confirmation-2 freeze?

## Missing references (verified to exist)

- José Pombal, Nuno M. Guerreiro, Ricardo Rei, André F. T. Martins. 2025. *Adding Chocolate to Mint: Mitigating Metric Interference in Machine Translation.* TACL 13:1319–1339. Directly relevant to using COMET-22 to evaluate policies trained on XCOMET/COMET-family rewards (M6).
- Miguel Moura Ramos, Patrick Fernandes, António Farinhas, André F. T. Martins. 2024. *Aligning Neural Machine Translation Models: Human Feedback in Training and Inference.* EAMT 2024, pp. 258–274. Early RL with COMET-QE rewards for MT.
- Hippolyte Gisserot-Boukhlef, Ricardo Rei, Emmanuel Malherbe, Céline Hudelot, Pierre Colombo, Nuno M. Guerreiro. 2024. *Is Preference Alignment Always the Best Option to Enhance LLM-Based Translation? An Empirical Analysis.* WMT 2024, pp. 1373–1392. Shows metric-specific gains that do not transfer across metrics under QE-driven preference optimization.
- Prasann Singhal, Tanya Goyal, Jiacheng Xu, Greg Durrett. 2024. *A Long Way to Go: Investigating Length Correlations in RLHF.* COLM 2024. Reward models paying for length, the general form of the embellishment finding.
- Lichang Chen, Chen Zhu, et al. 2024. *ODIN: Disentangled Reward Mitigates Hacking in RLHF.* ICML 2024 (PMLR 235:7935–7952). Length hacking and its mitigation.

## Scores

- **Soundness: 3 / 5.** The preregistration and reporting are exemplary, and the numbers I checked reproduce. But the central claims (value of safe calls, value of the policy anchor, the revised probe, the "new exploit types" argument) lack the baselines or controls needed to support them (M1–M4).
- **Excitement: 2.5 / 5.** A careful, honest negative-leaning study of a practical question. The net message, "guard everything known; the audit's safe calls barely beat clearing everything," limits the impact.
- **Overall Assessment: 2.5 / 5.** Findings-level as written. The methodology deserves publication, but for main track the audit must beat simple priors and literature-derived guard lists on fresh data.
- **Reviewer confidence: 4 / 5.** I know the QE-reward and GRPO literature well, and I checked the confirmation JSONs and several cited papers. I did not rerun training.
- **Reproducibility: 4 / 5.** Frozen protocols, hashes, per-output records, software versions and an independent recomputation are provided. Compute (~1,100 A100-hours for confirmation 2 alone) limits practical replication.

## What would most raise the score before the Jan 4 2027 deadline (prioritized)

1. **Add prior-based baselines (B3: failure-type prior; B4: reward-family × type prior), built only from pre-confirmation studies.** Score them on both confirmations at matched clearance, and add the weak-initial-policy/margin heuristic from Table 6 on both confirmations. If the audit loses, reframe honestly around hack-call enrichment. *Effort: 1–2 days, CPU only, from existing JSONs.*
2. **Re-analyze HB1 with a task-level permutation test and type-stratified enrichment, and count catastrophes per run (deduplicating self-reference/repetition).** Report the within-type enrichment (Strength 4) as the main hack-call result, and replace the "guard list from failures seen before" counterfactual with a literature-derived guard list (He et al. rules + WALAR's five failure modes). *Effort: 1 day, CPU.*
3. **Fix the anchor ablation:** recalibrate NLLB-anchor thresholds on the development studies (or compare at equal clearance), and temper the abstract's anchor claim to match the within-confirmation results. *Effort: 1 day; anchor translations already exist for the confirmations; the development studies need NLLB translations of the audit prompts (a few GPU-hours).*
4. **Validate the over-translation judge beyond Spanish and check it against duplication.** Add ≥40 items each for 2 confirmation-1 languages (e.g., Russian, Japanese, using fluent readers), plus a synthetic duplicate-output test. Otherwise remove "6 catastrophic over-translation exploits" from the abstract. *Effort: 3–5 days including annotator recruitment; judge reruns are about 1 GPU-hour.*
5. **Reframe the revised probe:** state that it abstains everywhere and so is untested as a discriminator, or run it on the existing Qwen/Llama development policies (audit only, no training) and correlate p with judge-measured over-translation in existing runs. *Effort: 1–2 days, a few GPU-hours, no RL.*
6. **Cut and restructure:** make the two confirmations the core of the paper; put development studies in one table; move the recipe (or most of it) to the appendix; drop the Kocmi accuracy mapping for the pooled delta; add the Pombal et al. metric-interference caveat and the missing references. *Effort: 2–3 days of writing.*
7. **(Stretch) A guarded confirmation:** a small set of runs on an unseen policy with all literature guards switched on, testing whether audit hack calls predict exploits that leak past known guards. This is the experiment that would establish the audit's distinctive value. *Effort: ~300–500 GPU-hours plus a frozen protocol; feasible only if started this week.*
