# Area Chair assessment (mock ARR, independent)

**Paper:** Auditing Translation Rewards Before Reinforcement Learning: What a Cheap Probe Clears, and What It Misses (commit 73b04c1)
**Line numbers** refer to `artifacts/panel_2026-12-09/paper_text.txt` (PDF line numbers).

## 1. Summary of contribution

The paper proposes a *policy-relative audit* of an MT reward before GRPO. For each (policy, reward, direction, failure type) it builds one controlled degenerate output h_k(x) (a copy of the source, a repeat, a wrong-language translation and so on) and estimates p_k = Pr[r(x, h_k) > r(x, y_init)] (Eq. 1, l.188-191). A frozen rule turns p_k into **hack** (p > 0.50), **safe** (p <= 0.05) or **abstain** (l.192-194). A safe call clears that failure type, and every other call puts it on a guard list (l.65-67, 223-229).

The calls are tested prospectively, with protocols and predictions hashed before training, over a chain of studies:
- scale and generalization studies (Tables 2-3, Sec. 5-6);
- a strengthening study plus a 2000-update stress arm (Sec. 7);
- two confirmations on unseen policy families (Sec. 8).

Confirmation 1 (gemma-2-9b) was mixed, and the audit did no better than "clear everything". The paper traces 6 of its 8 misses to a probe blind spot: QE rewards pay for fluent embellishment, which the append-another-item construction could not produce. A revised probe and a frozen hack-band hypothesis were then tested on Mistral-7B (confirmation 2). That test passed its frozen GO rule: hack cells realize more often (31.9% vs 12.3%), and none of the 25 catastrophic exploits fell in a safe cell.

The paper also reports a cost accounting (0.18-3.7% of RL compute) and an audit-guided recipe (C3). C3 beats a hindsight-chosen single reward (C1) by +0.0077 COMET-22, but it does no better than a language gate (C2, +0.0022) or guarding everything (C5, n.s.).

The contribution is primarily **methodological and empirical**: a carefully pre-registered evaluation of whether static reward probes predict RL failures in MT, with an honest qualified answer. It is not a new mitigation.

## 2. What works

- **Prospective discipline is exemplary for an NLP paper.** Every study is hashed before training. Amendments are dated (Appendix F). The trainer refuses unpinned runs (l.260-266). Post hoc analyses are labelled as such throughout: copy margin (l.342), guard coverage (l.408), C5 (l.611), realization ordering (l.739-741). The pre-registration files I checked agree with the text: `hackband_hypothesis.json` was frozen before the diagnosis, and `confirmation2_result.json` gives decision GO, HB1 CI [0.019, 0.425], HB2 by-band 21/4/0.
- **Negative results are not buried in the body.** The paper reports that confirmation 1 matched B1 (l.436-438), that hack calls have low precision (l.385-389), that the Zulu estimate drives the recipe gain and the pooled sign flips without Zulu (l.578-581), and that COMET-22 prefers the Swahili collapse (l.574-577). The padding-bug appendix is also a useful methodological contribution.
- **The blind-spot diagnosis is a real finding.** QE rewards (MetricX-24, CometKiwi-22) reward fluent, on-topic embellishment. A probe built by appending unrelated text gets penalised and therefore gives false safety (l.443-461). This lesson generalises beyond this paper: a safe call certifies one construction, not one failure.
- **The scope statement is right** (l.94-99, 691-692): "not exploitable the way we probed".
- **Clean experimental controls.** The manipulation check (the reward must rise by at least 0.01, l.198-201) stops non-optimizing runs from counting as robust. The batch-size robustness check (l.214-222) is a nice touch.

## 3. Concerns

### Major

**M1. The abstract's quality claim mixes credit for the audit with credit for any language guard.** The abstract says (l.33-37): "Used to choose reward guards, it prevents a wrong-language collapse in Swahili and Zulu, gaining +0.0077 COMET-22 over the best single reward, though guarding everything works as well." The evidence for each part:
- The collapse is prevented equally well by a plain language gate (C2; Table 4: C2 Swahili 1/1, Zulu 0/1).
- C3 vs C2 is only +0.0022 (l.592-593).
- C1 is a hindsight-chosen *single* QE reward with no language control (l.529-530). No practitioner would deploy it for Swahili after WALAR (Liu et al. 2026).
- The +0.0077 rests on Zulu. Without Zulu, C3 trails C1 by -0.0050 (l.578-580).
- In Swahili the primary metric itself is fooled (l.574-577).
- C3 still ends below its initial policy in Swahili and Zulu (l.587-590).

A reader of the abstract would come away believing the audit improves translation quality. The body does not support that.
*Fix (S):* Rewrite the abstract's recipe sentence (see Sec. 4). Name C2 as the relevant comparator. Do not headline +0.0077.

**M2. The abstract undersells the strongest evidence for the audit, and the paper never shows it.** The question "why audit if guard-all works?" is the paper's central vulnerability, and the paper concedes it (l.625-630: "Choosing fewer guards gains nothing here"). The confirmation-2 data contain a better answer than the paper gives. I tabulated `results/confirmation2_result.json` (exploratory, my own computation):

| Failure type | Hack cells realized | Non-hack cells realized | Catastrophic in hack cells |
|---|---|---|---|
| self-reference | 11 / 21 | 0 / 9 | 10 |
| wrong-language | 8 / 24 | 0 / 6 | 8 |
| repetition | 4 / 12 | 0 / 18 | 3 |

So within those three types, every realized exploit fell in a hack-called cell and every catastrophic one did too.

Two consequences follow:
- **Self-reference is the WALAR exploit, and it produced 0 realized cells in confirmation 1** (my tabulation of `confirmation_result.json`). A guard list built from past failures ("guard what has hurt us before") would have left it out, yet it caused 10 of the 25 catastrophic exploits in confirmation 2. The audit flagged it in exactly the reward-direction pairs where it occurred.
- This is the honest case for the audit. It produces a *reward-, policy- and direction-specific* vulnerability list that history and type-level priors cannot. That list is what you need when guards are not free, when you must choose *which reward* to train on, or when you need to find out that a new reward or policy pairing exposes an exploit nobody has seen yet.

The paper instead reports pooled enrichment, 31.9% vs 12.3% with CI lower bound 0.02 (l.480-482). That is the weakest presentation of this evidence.
*Fix (S-M):* Add a small per-type table or paragraph for confirmation 2, labelled exploratory. Add a "history baseline" B3 that clears types with no realized exploit in earlier studies, and show that it would have cleared self-reference. All the data exist.

**M3. HB2 ("no catastrophic exploit in a safe cell") is weak evidence on its own, and the abstract presents it as the headline.** Confirmation 2 has only 30 safe cells of 300 (l.474). Every one is on refusal, source-copy or unrelated-output, which are types that never went catastrophic anywhere in confirmation 2. If 30 of the 300 cells had been cleared at random, P(0 catastrophic among them) is about 0.064 (hypergeometric, 25 of 300). Cells are also correlated within tasks, so the effective evidence is weaker still.

The paper does acknowledge both facts (l.497-498, 702-704: "an audit that cleared nothing would also pass that part"). But the abstract's "It passed: none of the 25 catastrophic exploits ... fell in a cell the audit had cleared" (l.24-27) reads as a strong safety result. The secondary safe-clearance criterion S was MIXED (86.7%, Wilson 70.3-94.7, vs 80.3% for B1; l.493-495). Safe calls held in every seed for only 7/10 tasks (`confirmation2_result.json`, R). Neither fact is in the abstract.
*Fix (S):* In the abstract, state that the audit cleared about 10% of cells and that safe-call accuracy was MIXED (86.7% vs 80.3% for clearing everything). Lead with enrichment and the per-type separation from M2, not with zero catastrophic misses.

**M4. The revised over-translation probe is, in practice, "never clear over-translation".** On gemma it moved all 12 over-translation cells to abstain (l.455-459). On Mistral it called 0 of 10 over-translation tasks safe (l.476-477), and over-translation then realized in 18 of 30 cells. So the fix has never once produced a safe call. It is therefore untested as a *clearing* instrument: it cannot yet be told apart from simply deleting over-translation from the clearable types.

The paper also underplays a fact that favours the revision. Under the original probe, 12 confirmation-2 cells would have been safe and 6 of them realized (enru CometKiwi 3/3, enru MetricX 2/3, Spanish CometKiwi 1/3; `confirmation2_result.json` P). The abstract mentions only "would have cleared 1" catastrophic exploit.
*Fix (S):* Say explicitly that the revised probe has not yet issued a safe call. Report 6/12 realized under the original probe.

**M5. The abstract and intro are hard to read for a newcomer.** The abstract contains roughly 20 numbers and uses "cells", "tasks", "realized" and "4 times the updates" without defining them (l.13-31). C1-C5 appear only in Sec. 10, and C5 is defined two columns after Table 3, which omits it. Other undefined terms:
- "mechanistic rule" (l.600) is never introduced;
- "manipulation check" (l.271) appears only after its definition at l.198, which does not use that name;
- "cell" is defined only in a table caption (l.170-171);
- "Section C" (l.274) should be "Appendix C".

The contributions list counts "28 scale, 36 generalization and 12 stress runs" (l.75-76) but does not count the strengthening study (Sec. 7) that carries the 44-task hack-precision result.
*Fix (S):* Add a 4-line glossary paragraph at the end of Sec. 3 covering task, cell, realized, catastrophic, safe/hack/abstain correctness and the manipulation check. Add C5 as a column or row in Table 3. Cut the abstract to at most 8 numbers.

**M6. Positioning against Lyu et al. (2026) and He et al. (2024) needs sharpening.**
- *Lyu et al.* The paper says its hack call is Lyu et al.'s judge-acceptance factor (l.180-181). Its own reachability (propensity) probe *failed* (l.336-341): the German policy sampled copies more often than the Chinese policy but did not copy. That contradicts an exposure-times-acceptance model in this setting and deserves one explicit sentence. "In MT under QE rewards, the reward margin rather than the policy's propensity separated realized from unrealized copying" is a positioning claim, if hedged, since the margin result is post hoc and its fresh test was mixed (l.945-952).
- *He et al.* C5 (guard all) is essentially He et al.'s fixed heuristic penalties, and the paper says so (l.628-630). The intro should therefore say up front that the audit is *not* claimed to beat heuristic guarding on quality.
- *SimHack.* The contrast in the intro (l.68-72) is fine.
- *WALAR.* The language term is C2, which is fine. But WALAR's self-generated-reference exploit is exactly the self-reference type the audit caught in confirmation 2. That connection is the most compelling link to prior work and is not made.

*Fix (S).*

**M7. The paper is not yet submittable as is.**
- "[Pending: annotation in progress.]" (l.660).
- "TODO before submission: state recruitment, consent and compensation" (l.754-757).
- Sec. 11 promises a human validation that does not exist yet. Every claim rests on automatic indicators, and the authors themselves say "their errors bound every claim" (l.659-660). Some indicators share detectors with the guards, which makes them partly circular (l.559-562, 734-736).

If human results are not in by Jan 4, Sec. 11 should be cut to a single sentence in the Limitations.
*Fix (M if annotation completes, S to cut).*

### Minor

- m1. The abstract quotes 0.18% compute (l.32), the lowest figure. The contributions give 0.18-3.7% (l.89-90). Use the range in the abstract. (S)
- m2. Table 6 (l.~945) reports audit balanced accuracy 0.98 on the 100 development tasks. Next to the strengthening study's 8/44 hack precision (l.387), it looks selective. Add a strengthening-study row or caveat it in the caption. (S)
- m3. Table 2 mixes task-level and cell-level counts with "Ð" for empty cells (l.167; PDF glyph issue, presumably an em dash). Check the rendering. (S)
- m4. l.284-285: "even this interval is optimistic". Say why (tasks share rewards, policies and directions), and consider a cluster bootstrap by reward. (S)
- m5. COMET-22 shares a family with XCOMET (l.251-253), and it is fooled in Swahili. For the low-resource recipe, chrF should be co-primary, or an argument is needed for why COMET-22 remained primary there. (S, text only)
- m6. l.11-12: "safe call or a hack call or an abstention". Abstention is never defined operationally in the abstract. "abstains (neither clears nor flags)" would fix it. (S)
- m7. l.401: "realization ordered from hack through abstention to safe". Give the three rates. (S)
- m8. Pre-registration language. The catastrophic 0.50 threshold was chosen after confirmation 1 (l.700-701; also in `hackband_hypothesis.json`). Mention this in Sec. 8 where HB2 is introduced, not only in the Limitations. (S)
- m9. l.122: the self-citation "(Thompson, 2026)" is fine in the third person. Check that it does not leak anonymity together with the lab-specific cluster details in Compute. (S)

### Page budget

The body ends on page 8: the Conclusion (l.676-692) closes page 8, and the Limitations start on page 9. This is compliant, but there is no slack. Adding M2's table and M5's glossary will need cuts. Candidates:
- the batch-size paragraph (l.214-222) moves to the appendix (about 9 lines);
- the policy-scale reward-scale paragraph (l.308-314) shrinks;
- the strengthening-study guard-coverage paragraph (l.404-419) shrinks to 4 lines.

## 4. Suggested reframing (concrete text)

**Thesis to adopt.** *A cheap probe can make reward-specific negative claims ("this reward does not pay for X as constructed") that hold up prospectively, and it can identify which reward-policy-direction pairs are exposed to which exploit. It cannot certify failures it does not construct, and it cannot forecast which exposure the policy will exploit.* The recipe becomes supporting evidence that "guard what is not cleared" is sufficient. It is not evidence that the audit improves quality.

**Proposed abstract (replace l.12-39; about 170 words):**

> Quality-estimation (QE) rewards let reinforcement learning improve machine translation without references, but policies learn to exploit them, for example by answering in the wrong language. We ask what a developer can learn about a reward before paying for training. A policy-relative audit measures how often a reward prefers a controlled degenerate output to the initial policy's own translation; a frozen rule turns that rate into a safe call (clear this failure), a hack call or an abstention. Across GRPO studies frozen before training, safe calls held in 36 of 36 scale tasks and 27 of 34 generalization tasks. On an unseen policy, however, they did no better than clearing everything: QE rewards pay for fluent embellishment, which our over-translation probe never built. With a revised probe, a frozen test on a new model family passed: hack-called cells realized more often (31.9% vs 12.3%), every catastrophic self-reference, wrong-language and repetition exploit fell in a hack-called cell, and no catastrophic exploit fell in a cleared one. But the audit cleared only 10% of cells. Guarding every non-cleared failure prevented a low-resource collapse; so did a plain language gate and guarding everything. The audit costs 0.2-3.7% of RL compute. It is a reward-specific vulnerability screen, and its safe calls mean "not exploitable the way we probed."

(The self-reference/wrong-language/repetition clause needs a frozen-file-backed macro and an "(exploratory)" tag, or should be dropped if the authors will not add the analysis.)

**Intro changes:**
1. After l.56 add: "Guarding every known failure is a strong default (He et al., 2024; Liu et al., 2026), but it presupposes knowing which failures a given reward exposes for a given policy and language. Our audit is a way to find that list before training, and the question we test is whether its clearances and flags hold up."
2. Replace the 4th contribution bullet (l.91-93) with: "• a recipe case study showing that guarding what the audit does not clear is sufficient to prevent the exploits that occurred, and matches both a language gate and guarding everything in quality; the audit's value is its reward-specific vulnerability list, not a quality gain."
3. Add to l.94-99: "In particular, a hack call is a property of the reward and does not predict realization (22% of hack-called cells realized in our strengthening study); unlike Lyu et al. (2026), we find the policy's propensity to sample an exploit did not separate realized from unrealized copying."
4. Promote the blind-spot finding into the second contribution bullet title: "QE rewards pay for fluent embellishment, a failure our original probe could not construct."

Effort: abstract and intro rewrite S; per-type analysis plus B3 baseline M (data exist; needs a script and SSOT macros); glossary and Table 3 C5 column S.

## 5. Scores

- **Soundness: 3.5 / 5.** The pre-registration and auditing are unusually careful, and the caveats are disclosed. Where it falls short: the headline safety result (HB2) is statistically thin and partly a matter of which types were cleared; the safe-call accuracy in both confirmations is indistinguishable from B1; human validation is missing; and the low-resource quality result rests on a fooled metric and one language.
- **Excitement: 2.5 / 5.** This is a useful, honest qualified-negative result with a good lesson (probes certify constructions, not failures). The practical payoff is muted by the guard-all equivalence. As currently framed it reads as a chronicle of studies rather than one sharp finding.
- **Overall Assessment: 3.0 / 5, Findings.** Main track would need the reframing plus the per-type evidence in M2, human validation of the indicators, and either a setting where guard selectivity matters (costly or noisy guards, or reward selection) or a cleanly prospective demonstration of exposure detection beyond history-based guard lists.
- **Confidence: 4 / 5.** I checked the frozen hack-band hypothesis and the confirmation result files directly. I did not re-run any training-side analyses.

## 6. Verdict: what most raises the score before Jan 4, 2027

1. Reframe the abstract and intro around reward-specific vulnerability screening. Stop headlining +0.0077 or "it passed" without the 10%-cleared and MIXED-S caveats, and name the language-gate and guard-all equivalence plainly (M1, M3).
2. Add the confirmation-2 per-type separation and a history-based guard-list baseline (M2): self-reference was unseen in confirmation 1 yet caused 10 of the 25 catastrophic exploits, all flagged. This is the best answer to "why audit if guard-all works?".
3. Finish or cut the human indicator validation, and remove the TODO and Pending markers (M7). Also fix the newcomer glossary and C5 table issues within the 8-page limit (M5).
