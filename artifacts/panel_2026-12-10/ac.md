# Mock ARR review: Area Chair-level Reviewer 3

Paper: "Auditing Translation Rewards Before Reinforcement Learning: What a Cheap Probe Clears, and What It Misses" (main.pdf at commit 11b408f, 19 pages; body ends on p. 8).
Line numbers are the PDF review line numbers. Where the two-column extraction made a number uncertain I write "~L.".

## Summary of contribution

The paper proposes a pre-training audit for QE rewards used in MT reinforcement learning. For each of a fixed list of named failure types (copying, refusal, repetition, truncation, plus 6 added later), it builds a controlled degenerate output and measures how often the reward prefers it to the *initial policy's own* translation. A frozen two-threshold rule turns that rate into safe, hack or abstain. The authors test the calls prospectively in a long series of preregistered GRPO studies (Qwen, Llama) and two confirmations on unseen families (Gemma-2-9B, Mistral-7B). The honest bottom line: hack calls have low precision but are enriched for realized exploits (31.9% vs 12.3% in confirmation 2). Safe calls are reliable only for the constructions probed, and in confirmation 2 they cover just 10% of cells. A guard recipe built from the audit stops a wrong-language collapse, but guarding every type works just as well.

I *can* state the contribution, but the paper states it three different ways: (a) a tool that clears rewards (title, "what a cheap probe clears"), (b) a guard-list generator (abstract end, Conclusion), (c) a methodological case study in prospective evaluation of reward audits. The evidence supports (c) best, (b) partially, and (a) weakly. That mismatch is the main framing problem.

## Strengths

1. **Unusual methodological rigor.** Every study is frozen in hashed protocol and prediction files before training, the trainer refuses to run if a hash does not match (L.267-275), and there is a dated chronology (App. K). Post hoc elements are labelled as such almost everywhere. ACL papers on reward hacking rarely do this, and it makes the negative results believable.
2. **Candid reporting of negative and mixed results.** Confirmation 1 is reported as MIXED/DISCUSS (~L.416-430). Safe calls are shown to be no better than clearing everything (B1) there. The probe blind spot is diagnosed and then validated with a human-checked judge (App. G). The recipe's headline gain is shown to rest on Zulu (~L.590-600). Reviewers will trust this paper.
3. **The padding-bug appendix (App. C)** is a useful cautionary result: a right-padding bug manufactured a dramatic refusal collapse. Many GRPO-for-MT papers could carry the same artifact. It deserves a sentence in the intro, not just a pointer.
4. **Policy-relative anchoring is a clean idea**, and the frozen comparison against a fixed NLLB anchor (~L.500-520) is a good ablation, even though the result is more nuanced than the abstract says (see W2).
5. **Practical cost accounting** (0.18%-3.7% of RL compute; Sec. 9) is traceable to results/cost_analysis.json. I spot-checked it: 6.25 vs 401.7 A100-h, and 2.01 vs 1137.5 A100-h. The confirmation 2 numbers (23/72, 28/228, diff 0.197 [0.019, 0.425], HB2 21/4/0) match results/confirmation2_result.json.
6. **Human validation of the indicators** (Sec. 11) and the resulting finding that the length-based over-translation indicator has 22% recall is a real, citable fact for anyone using length rules as hack detectors.

## Weaknesses

### Major

**M1. The audit's marginal value over the trivial alternative is not shown.** The paper's final value proposition (L.38-41, Conclusion ~L.683-690) is that the audit "finds the failures worth guarding before a training run shows them". But:
- the failure types are a hand-specified list of 10 (Table 5);
- guarding all of them (C5) "matches C3, with no detectable difference" (~L.625-640), and unselected guards rarely fire on good translations (≤3.5% on initial outputs, 1.5-7.0% on references);
- the strongest confirmation 2 argument, 14 catastrophes of types confirmation 1 never produced, 13 of them called hack (~L.495-505), compares the audit against "a guard list built from failures seen before". That is a straw baseline. Self-reference, the dominant new type, was already documented by Liu et al. (2026), whom the paper cites (L.97-101). A practitioner who simply guards the 10 listed types catches all 14 too.

So in the regime tested, a developer gets the same outcome without running the audit. The paper needs either (i) a setting where guarding everything is costly (noisy guards, quality loss, many types), so selectivity matters, or (ii) a reframing where the audit's value is *prioritization and diagnosis*, with a measured benefit. As written, the Conclusion's claim does not follow from the evidence. This is my single biggest concern.

**M2. Abstract and intro overstate several results relative to the body.**
- "Anchoring on the policy matters" (L.28-30). In the body (~L.505-520), the pooled AUC gain (+0.07) "comes from the difference between policies". Within a confirmation the policy anchor ranks no better (+0.03 [−0.04, +0.11]) and in confirmation 1 *worse* (−0.11 [−0.22, −0.01]). The surviving argument is threshold-specific: under the frozen thresholds a fixed anchor clears 55% of cells, including 3 catastrophes. The abstract should say exactly that and not claim a general need for the policy anchor.
- "no catastrophic exploit fell in a cell it cleared" (L.25-26; intro L.84-88). The audit cleared 30 of 300 cells, and random clearance of the same size misses every catastrophe with probability 6.4% (~L.495). The Limitations section concedes this (an audit that clears nothing passes too), but the abstract and contribution bullets present it as a headline. Also, the catastrophic threshold was chosen after confirmation 1 (Limitations), so "frozen test" in L.85-86 needs qualifying.
- Intro bullet 2 (L.77-83) says safe calls "held throughout the development studies". Section 7 reports 24/27 and 42/43 safe tasks correct and 3 failed safe cells in the stress test (~L.395-410), so they did not always hold.
- "revealed only by a judge validated against human labels" (L.33-35). The judge is validated only in Spanish (App. G). The 6 catastrophic over-translation cells in confirmation 1 are in gu/is/ja/ru/sw and others, where the judge is unvalidated. The abstract should say "validated on Spanish".

**M3. Thin evidence for positive calls, and the paper keeps changing the yardstick.** Hack precision is low everywhere: 1/2 tasks in scale, 4/4 in generalization, 8/44 and 1/6 in strengthening, 3/12 cells in confirmation 1, 23/72 in confirmation 2. The copy-margin explanation was post hoc and failed its fresh test (App. B: 0/1 on the predicted hack). The confirmation 2 "hack band" hypothesis was only formulated after the safe-call hypothesis came out MIXED in confirmation 1. Each step is disclosed, but together they read as a moving target. The AC needs one primary claim with one primary test. Confirmation 2's HB1 (hack-call enrichment, lower bound 0.019) is the cleanest prospective result in the paper, and it is barely above zero, from one policy family, 10 tasks, and correlated seeds. The task-level bootstrap is right, but with 10 tasks the interval is fragile.

**M4. The recipe section (Sec. 10) takes about a quarter of the body for a result that does not support the audit specifically.** The primary C3−C1 estimate (+0.0077) rests on Zulu. Without it C3 *trails* C1 (−0.0050). C3 vs a language gate is +0.0022, and C3 ≈ C5. The Gujarati follow-up (~L.645-668) is the one place where audit-selected guards beat a gate (+0.0392), but it covers two cells chosen after over-translation was seen there, and the Limitations section admits it "says nothing about how often". The section is honest, but it dilutes the paper. I would cut it to about one column, framed as "the audit's list is sufficient, though not necessary", and move the rest to an appendix.

**M5. Too many studies for a busy reader.** I count 12 named units in the body: scale study (two arms), corrected grids, generalization, copy-margin freeze, reachability probe, strengthening (main + second family), stress arm, confirmation 1, revised probe, confirmation 2, anchor ablation, recipe (C1-C5), Gujarati follow-up, third seed, human validation. Each comes with its own denominator (tasks vs cells vs runs, called vs all, frozen vs exploratory). App. K even says "the denominators differ by design". An AC skimming the paper cannot work out which result is primary. See Presentation.

### Minor

- m1. Table 2 (~L.267-280) mixes "corrected fixed-rule grid" and "corrected policy-relative grid" with no definition of the fixed-rule grid anywhere in the body. Either define it or drop the row.
- m2. B2 ("clears targets with earlier WMT human judgments", ~L.425-428) is undefined. Clears them on what criterion? It is reported once and then disappears.
- m3. Confirmation settings (2000 updates, KL 0.01) and the Gemma/Mistral/Llama parameterization (LoRA or full? LR?) are not in Table 1, which claims to list "frozen training and audit settings". The training-set size (number of OPUS-100 prompts) is not stated anywhere I could find.
- m4. The Section 6 heading names Japanese and Russian as "new target languages", but these are new only for the larger policy. Fine, but the scale vs generalization distinction (new rewards vs new languages, two different policies) is hard to follow.
- m5. "0.77 points maps to about 85% system-level human agreement (Kocmi et al., 2024b)" (~L.581-583). This is the conversion for a *system-level* delta, while the C3−C1 estimate is a difference of *changes* pooled over languages. That use of the table is questionable. Drop it or hedge it.
- m6. COMET-22 is "fooled" by the Swahili collapse (~L.585-590), yet it remains the primary quality metric of the recipe. Freezing a COMET-22 primary for a low-resource collapse setting is a design weakness. Say explicitly that chrF (or the language-filtered COMET) would have been the better primary.
- m7. The Section 2 "Predicting hacking" paragraph (L.161-188) ends with an exploratory exposure analysis ("ranks the unrealized German copy task above 3 of 4 realized ones"). That is a result, and it belongs in Sec. 6 or an appendix, not Related Work.
- m8. Figure 1 shows 96 tasks, Table 2 counts different subsets, and App. B uses 100. Readers will notice. One sentence in the Fig. 1 caption reconciling them would help (App. K does this, but too late).
- m9. Reference list: some entries look mangled in extraction (Jiang et al. 2023 "Mistral 7b" with authors split; Kovacs et al. 2024). Check the .bib author fields render correctly. "Wmt24++" and "Helping or herding? reward model..." need case protection in the .bib.
- m10. The Thompson (2026) self-citation is fine for anonymity (third person), but it is cited only for a generic claim (metric reliability varies by pair). Reviewers may see it as self-promotional. Consider adding a second, non-self citation for the same point.

## Presentation and clarity

1. **Abstract (L.13-41) is dense and uses undefined terms.** "Cells", "realized", "catastrophic", "cleared", "safe call" and "hack call" all appear before definition. "14 catastrophic exploits were of types the first confirmation never produced" (L.22-24) makes the reader hold two confirmations in mind before knowing what either is. Suggested rewrite of the middle: "On a model family unseen during development (Mistral-7B, 30 runs), cells the audit flagged were 2.6x as likely to be exploited (31.9% vs 12.3%), and it flagged 13 of 14 catastrophic exploits of types absent from an earlier confirmation. Its safe calls are its weak side: ..." Cut the cost and recipe sentences to one clause each.
2. **Title vs content.** "What a Cheap Probe Clears" foregrounds safe calls, which the paper itself calls the audit's weak side (L.30-33). Consider something like "Auditing Translation Rewards Before RL: A Prospective Test of What Cheap Probes Catch and Miss".
3. **Intro (L.105-116)** never states the hypotheses being tested. Add a two-line "We test two claims: (H1) safe calls hold; (H2) hack calls are enriched for realized exploits", and map each later section to H1/H2.
4. **Contribution bullets (L.119-197)** mix study inventory ("28 scale, 36 generalization and 12 stress runs") with findings. Lead with findings. Move the run counts to Sec. 4.
5. **Section order.** Sections 5-7 are development studies, and the confirmations (Sec. 8) are where the real test is. I suggest collapsing 5-7 into one "Development studies" section of about 1.5 columns with Table 2, giving Sec. 8 more space, and demoting the copy-margin narrative (Sec. 6 "What distinguishes the German miss", ~L.355-372) to App. B. That paragraph alone uses four numbers and two frozen probes to explain one miss.
6. **Confirmation 2 is split across columns and interleaved with "Is the policy anchor needed?"** and the start of Sec. 9 (~L.480-535). The "Confirmation 2: result" paragraph appears after the setup, the hack-band hypothesis and part of the anchor ablation in reading order. Make sure the float placement keeps the result directly after its setup, and give confirmation 2 one summary table: calls × realized × catastrophic, audit vs B1 vs fixed anchor. This is the paper's main evidence, and it currently exists only as prose numbers.
7. **Hard sentences.**
   - "Counting each seed, the audit called 72 of 300 cells hack, 30 safe and 198 abstain; the original probe would have called 4 of the 10 over-translation tasks safe, the revised probe none." (~L.470-475). This switches between cells and tasks in one sentence. Split it.
   - "Per task and failure type, hack calls realized in some seed in 46% of 24 cases, abstentions in 23% of 66, safe calls never." Give the counts (11/24, 15/66, 0/10).
   - "The frozen mechanistic rule holds in 6 of 64 language, seed and guard cells, two in one seed and four in the other, but no cell holds in both (0 replicate)." (~L.616-620). The "mechanistic rule" is never defined in the body. Define it or drop the sentence.
   - "When it named the primary estimate, its author had seen per-run quality changes of the unguarded and reused C1 runs, though of no C3 run." (~L.572-575). Honest but confusing ("its author" = the amendment's author?). Rewrite: "The amendment fixing the primary estimate was written after we had seen per-run quality changes for C4 and the reused C1 runs, but none for C3."
8. **Glossary placement.** Appendix F defines the vocabulary the whole paper depends on. Put a 4-line version (task, cell, realized, catastrophic) in Section 3, which currently spends space on the 0.01 manipulation check instead.

## Checklist and desk-reject audit

**Desk-reject items**
- Page limit: the body (Sections 1-12) ends on p. 8, and Limitations starts after the Conclusion on p. 8/9. **OK**, but there is no slack. Any added table (e.g., the confirmation 2 table I request) must be offset by cuts. Sec. 10 is the obvious place.
- Required sections: Limitations is present, unnumbered, after the Conclusion. **OK.** The Ethics statement and Compute section are fine as unnumbered sections (they do not count toward the limit).
- Anonymity: "Anonymous ACL submission". No URLs, GitHub links or acknowledgements in main.tex. Self-citation (Thompson 2026) is in third person, which is **OK**. Risks: (a) App. K and the Appendix D text refer to "the released repository" with no anonymized link. Either provide an anonymous.4open.science link or say "in the supplementary material". (b) The checklist's D1 points to `docs/INDICATOR_HUMAN_EVAL_GUIDE.md` in the supplementary material. Make sure the uploaded supplement is scrubbed of names, usernames, cluster paths (e.g., /home/<user>, /nobackup), lab names and git metadata. (c) "an unpaid volunteer outside the lab" (Ethics) is harmless.
- Annotator description: one annotator is an author. That is disclosed, which is good.

**Checklist pointer accuracy (responsible_nlp_checklist.md vs PDF)**
- A1, A2: accurate. The "Operational reading" paragraph is in Sec. 3 (L.264-266, 230-232).
- B1, B2, B3, B4: accurate (App. D, Table 7).
- **B5: inaccurate pointer.** "Table 1 (languages, directions, sources)": Table 1 lists training and audit hyperparameters, not languages or directions. Point to Sec. 4, Sec. 6, Sec. 8 and Table 3/4 for languages, and App. A for language-ID label sets.
- **B6: partly inaccurate.** "Section 4 (training prompts)": Section 4 names OPUS-100 but gives no count of training prompts. Add the number to Sec. 4 or Table 1, or fix the pointer.
- C1: the Compute section reports GPU-hours only for the scale study, the corrected rerun, and the two confirmations. Generalization, strengthening, stress, recipe, judge and audit compute are missing, so there is no total. Either add a total or answer "partially".
- **C2: overclaims.** "Table 1 lists every frozen training and audit setting." Table 1 lacks the confirmation/stress settings (2000 updates, KL 0.01), the parameterization and LR for Llama, Gemma and Mistral, and the training-set size. Add those rows or soften the claim.
- C3: accurate.
- C4: mostly accurate. App. G states greedy decoding for the judge, but App. I (MQM-style judge) gives no decoding settings or prompt. Add them or point to the supplement.
- D1: accurate (App. E), provided the supplement actually contains the hint table.
- D2: the paper says unpaid volunteer. The checklist adds "each sheet took about an hour", which is not in the paper (fine for the form).
- D3: accurate.
- **D5: wording mismatch.** The checklist says "two fluent second-language Spanish readers"; the PDF (Sec. 11) says "2 second-language Spanish readers" (no "fluent"). Align them.
- D4/E1: flagged for the authors to decide. Note that BYU may expect an IRB "not human subjects research" determination even for an author plus one volunteer. Check before answering "No".

## Scores

- **Soundness: 3.5 / 5.** Exceptionally careful prospective process and verified numbers, but the headline positive claims rest on one confirmation family (10 tasks), post hoc thresholds (catastrophic, copy margin), and a Spanish-only judge validation.
- **Excitement: 2.5 / 5.** The policy-relative audit is a modest idea, and the paper's own results show it adds little over guarding every listed failure. The methodological lessons (preregistration in RL-for-MT, padding artifact, length-indicator blindness) are what people will cite.
- **Overall Assessment: 3.0 / 5 (Findings).** Solid and honest, but the contribution as framed (an audit that clears or selects) is not shown to beat trivial baselines in a way a practitioner would act on.
- **Confidence: 4 / 5.** I read the whole paper and appendices and spot-checked the key confirmation and cost numbers against results/. I did not re-run any analysis.

## Recommendation

**Findings.** The single biggest reason: the paper never shows that the audit changes a practitioner's outcome relative to the obvious alternative of guarding every listed failure type. Its own C5 condition and the confirmation 2 baselines suggest it does not, and the framing (title, abstract, conclusion) claims more than the evidence supports. Main track would need either a demonstrated benefit of selectivity or a reframing as a prospective-evaluation methodology paper, with confirmation 2 as the centerpiece.

## What would most raise the score before Jan 4 2027 (prioritized)

1. **Reframe around what the evidence supports** (about 1-2 days, writing only). Make it "a preregistered prospective test of a cheap reward audit: hack flags are enriched, safe calls are only as good as their probes, and selectivity did not matter here". Rewrite the title, abstract, intro bullets and conclusion. Remove "anchoring matters" as a general claim (keep the threshold-specific version), qualify "no catastrophic exploit in a cleared cell" with the 10%/6.4% context in the abstract itself, and fix intro bullet 2 ("held throughout"). This alone moves Excitement and Overall by about +0.5, because the reviewer stops penalizing overclaiming.
2. **Add a guard-everything baseline to the confirmation 2 analysis** (about 0.5 day, analysis only, no new runs). Report B0 = "guard/flag all 10 types" alongside B1 and the fixed anchor, and state plainly what the audit adds over B0, e.g. a ranked list with 2.6x enrichment, or fewer guards at equal coverage. If you can quantify a cost of unneeded guards (false-alarm rate on references, 1.5-7.0%, already measured), turn it into a precision/coverage trade-off figure. This addresses M1 head-on.
3. **One confirmation 2 summary table plus restructuring** (about 1-2 days). Collapse Sections 5-7 into one development section, move the copy-margin story and most of Sec. 10 to the appendices, and spend the space on a confirmation 2 table (audit vs B1 vs fixed anchor vs B0: realized, catastrophic, cleared). This fixes M4/M5 and keeps the paper at 8 pages.
4. **Extend the judge validation beyond Spanish** (about 2-4 days if a second-language annotator for any non-Spanish confirmation 1 target is available; otherwise skip). Even 30-40 items in one more language would back the abstract's confirmation 1 claim. If that is infeasible, hedge the claim to "validated on Spanish".
5. **Checklist and reproducibility fixes** (about 2-3 hours). Fix the B5, B6 and C2 pointers and the D5 wording. Add the confirmation hyperparameters, policy parameterizations and training-set size to Table 1. Add a total compute figure. Provide an anonymized code link or a "supplementary material" statement in place of "the released repository". Scrub the supplement for identifying paths.
6. **Optional, with GPU budget: a second fresh confirmation family** (about 1-2 weeks of queue time, high effort). A third family, run with the confirmation 2 protocol unchanged, would turn HB1 from "barely above zero on one family" into a replicated finding. This is the only item that would substantially raise Soundness, but it is risky before Jan 4. Do it only if items 1-3 are done.
