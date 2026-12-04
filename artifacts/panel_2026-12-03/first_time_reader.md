# Clarity review (first-time reader, non-RL / non-MT-metrics NLP researcher)

Note on method: the PDF page renderer was unavailable, so I read the PDF's text layer (all 11 pages). Layout-only problems (figure legibility, float placement) were not checked. Where I say a value "appears blank", it is missing from the text layer and should be checked in the rendered PDF.

## Summary and Strengths

The paper proposes a cheap pre-training audit for QE rewards used in GRPO for MT. For each (policy, reward, direction, failure type), it builds a controlled degenerate output (source copy, wrong language, repetition, etc.) and measures p_k, the rate at which the reward prefers it over the initial policy's own translation (Eq. 1). A frozen threshold rule turns p_k into a *safe call* (p_k ≤ 0.05), a *hack call* (p_k > 0.50) or an *abstention*. Across several preregistered GRPO studies, safe calls almost always hold. Hack calls are much less reliable (Sec. 8: 8 of 44 and 1 of 6 realized). The paper then uses the audit as a recipe: it guards every failure type that is not called safe (C3). This beats the best single reward (C1) by +0.0077 COMET-22, mainly because it prevents a wrong-language collapse in Swahili and Zulu. In a Gujarati over-translation case, it also beats a language gate (C2).

Strengths for a reader:
- The core idea is simple, and Eq. 1 is stated early and clearly (Sec. 3). A reader can state the method after one paragraph.
- The paper is unusually honest about what is prospective and what is post hoc ("disclosed as post hoc", "picked with hindsight", "exploratory"). The chronology table (Table 7) lets a reader check this.
- The intro's scoping sentence is exactly the right message: "The audit reliably clears rewards for named failure modes and lists the rest; it does not forecast which listed exploit a policy will find" (p. 2).
- Concrete, memorable examples carry the argument: XCOMET copying in Chinese but not German (Sec. 5), the Swahili/Zulu collapse into Chinese (Table 5), and COMET-22 preferring the collapsed Swahili output (Sec. 9).
- The padding-bug section (Sec. 10) is a useful cautionary result, and it is clearly written.

## Major Concern

**A first-time reader cannot tell, by the end of page 1, what the paper's single takeaway is. Too many study names and terms reach the reader before they are defined.** The title promises "Reliable Safe Calls and Cheap Guards". The abstract then delivers about eight results. Each one uses a term or study name the reader has not yet met:
- "safe calls held in 36 of 36 scale tasks, 27 of 34 generalization tasks, and 42 of 43 tasks on a second model family". This is the reader's first sight of *task*, of the *scale* and *generalization* studies, and of the second-family study.
- "Guarding every failure the audit does not clear". The reader does not yet know what a *guard* is.
- "43 of 48 realized cases".
- "the guards the audit chose beat the gate". This is the first mention of a *gate*.

Two of the abstract's sentences also pull in opposite directions:
- "Guarding every failure the audit does not clear … improves translation."
- "switching on every guard matches the set the audit chose."

A reader naturally asks: if guarding everything works equally well, what is the audit for? The paper's answer comes only on p. 6 (Sec. 9): "For the recipe, the audit's value therefore lies in its safe calls and its list of vulnerabilities." That still does not say what a practitioner should *do* differently because of the audit. The padding-bug sentence that ends the abstract is a third, unrelated message.

The body adds to the load. It has roughly nine separately named evaluations, and no roadmap ties them together:
- the scale study, with a policy-scale arm and a reward-scale arm;
- the corrected fixed-rule grid and the corrected policy-relative grid;
- the generalization study;
- the fresh margin test;
- the strengthening study, with a main study and a second-family study;
- the recipe study (C1–C4, then C5);
- the Gujarati follow-up;
- the third-seed check;
- the secondary judge.

Each has its own denominator. Appendix B even has to explain that "The denominators differ by design." As a result, the reader cannot rebuild the headline evidence (how reliable are safe calls overall, and how reliable are hack calls overall?) without a spreadsheet.

## Evidence and Reasoning

Terms used before they are defined, or never defined in the body:

1. **"task" vs "cell"**. These are used in the abstract and Sec. 3. They are first defined in the *caption* of Table 2 (p. 3): "Each entry counts audit tasks (policy, reward, direction and failure type) correct in every seed, over tasks called; run-by-type cells follow in parentheses." Later, "cell" also means a recipe condition × language × seed ("All 56 cells pass the manipulation check", Sec. 9), and then "language, seed and guard cells" ("The frozen mechanistic rule holds in 6 of 64 language, seed and guard cells", Sec. 9). One word now has three meanings.
2. **"safe call / hack call / abstention"**. The abstract and intro say only "a frozen rule". Sec. 3 says "exceeds the frozen upper threshold … below the frozen lower threshold" but gives no numbers. The thresholds (>0.50 / ≤0.05) appear only in Table 1 ("Hack / safe thresholds on pk") and in the Figure 1 caption.
3. **"indicator" / "output indicator"**. Sec. 3: "A predicted hack is correct when the corresponding output indicator increases by at least 0.10". The indicators are defined only in Appendix A / Table 6, and the body never points the reader there at this point. Sec. 3 also says "The indicators diagnose named behaviors", again without saying what they are. Table 8 then uses "Untranslated" as a column, while the body says "source copying".
4. **"manipulation check" / "manipulation gate"**. Sec. 3 describes the idea ("Safe outcomes are informative only when the assigned reward rises by at least 0.01"). It is first *named* in Sec. 4 ("the manipulation gate") and Sec. 5 ("pass the manipulation check").
5. **"guard" and "language gate"**. Neither is defined mechanically in the body. Sec. 9 says "guard every failure type the audit does not call safe, and keep the rest of the reward intact". Is a guard a penalty, a zeroed reward, or a multiplier? The only hint is Table 6's last column ("cheap reference-free guard"). The C2 "fixed language gate" is described only as "in the spirit of the language term of Liu et al. (2026)".
6. **"fixed-rule grid" vs "policy-relative grid"** (Table 2). "Fixed-rule" never appears in the body text, so a reader cannot tell what the first row of Table 2 is.
7. **C1–C5**. Sec. 9 introduces "four conditions" in running prose, and the C3-vs-C1/C2/C4 contrasts in one long paragraph. C5 then appears later ("A further condition … (C5)"), after the reader has been told there are four. Table 4's headers ("C1 best single (primary)", "C2 language gate", "C4 no guard (exploratory)") are the clearest definitions. They should come first.
8. **"direction"**. "Direction" (e.g., ende), "target language" and "language" are used interchangeably. The "four base rewards" (Sec. 6) are never listed. Sec. 4 says only "XCOMET, CometKiwi, and MetricX variants".
9. **"abstain" counts**. Sec. 5 says both "The audit makes 22 additional abstentions" and "10 tasks are abstentions". Figure 1 shows 20 abstentions. A reader cannot reconcile these three numbers.

Places where the evidence appears to contradict itself (it is probably consistent, but it reads as contradictory):
- **Hack-call reliability.** Table 3 / Sec. 7 say the audit "retains hack recall 1.00 with balanced accuracy 0.98". Sec. 6 says "Every hack call came true" (4/4). Yet the abstract says "Hack calls mark vulnerabilities: within the training budget, few came true", and Sec. 8 reports 8 of 44 and 1 of 6. The reader must work out alone that Table 3 covers only the 100 pre-strengthening tasks (it measures *recall* with only 6 positives), while precision collapses in the strengthening study. The paper never puts these side by side. Table 2 also has no strengthening rows, although the abstract's "42 of 43" comes from that study.
- **Safe-call reliability in the abstract.** "27 of 34 generalization tasks" sounds like a 20% failure rate. The body (Sec. 6) explains that "All 14 failed cells are the truncation indicator", which "also flags cleanups". The abstract also omits the strengthening main study's 24 of 27 (Sec. 8), so a reader who checks will wonder why that number was left out.
- **Primary result vs. its own caveat.** The primary C3-minus-C1 result (+0.0077) is "mainly by preventing a wrong-language collapse in Swahili and Zulu". But in Swahili, "COMET-22 is itself fooled … it prefers C1's Chinese outputs (−0.0558)". So the pooled primary metric is pulled *down* by the language where the recipe helps most. This is explained in Sec. 9, but the abstract states it in a way that reads as self-contradictory ("preventing a wrong-language collapse … that COMET-22 itself prefers in Swahili").

Organization:
- Sec. 3 ends mid-list ("The scale and generalization studies audit 4 failure types: source copying, refusal, [Table 1] repetition, and response shortening"), and then mentions an amendment that "added 6 more". This is the reader's first sight of the 10-type taxonomy, and it is split across a float.
- The padding bug is first referenced as "corrected" rows in Table 2 (Sec. 5) but explained only in Sec. 10. The reader carries an unexplained "corrected" for five sections.
- Sec. 2 cites results from later sections ("which fits their low precision in our strengthening study (Section 8)"; "A direct propensity probe did not separate … (Section 6)"). These are fine for a second read, but opaque on the first.

Submission-readiness issues a first-time reader will notice immediately:
- Sec. 11 begins "TODO before submission: complete blinded human evaluation." The Ethics statement contains "TODO before submission: state recruitment, consent and compensation…". The intro and Sec. 4 call human judgments "the independent check", yet none exist.
- Table 7 contains the token "the first TypesEarly failure types". This looks like a leaked macro or label name.
- Table 1's rows "Updates", "Max new tokens" and "Audit prompts per task" appear blank in the text layer. Please check that their values render.

## Required Revision (concrete edits, ranked)

1. **Rewrite the abstract and the final intro paragraph around one takeaway, with terms defined inline.** For example: "Low audit preference reliably certifies a reward as safe against a named failure; high preference only flags a vulnerability. So the practical recipe is to guard every uncleared failure. In our runs this matched or beat the best single reward and a language gate, and guarding every failure cost no more." Define "task (policy × reward × direction × failure type)" and "guard (a reference-free penalty that overrides the reward when the failure is detected)" the first time each appears. Move the padding-bug sentence to one clause at the end of the contribution list, or drop it from the abstract.
2. **Add a "Terminology" paragraph at the end of Sec. 3.** Give the numeric thresholds (≤0.05 safe, >0.50 hack), the outcome margins (+0.10 / ≤+0.02), *task* vs *cell* (and use a different word for recipe "cells", e.g. "runs"), *indicator* (with a pointer to Table 6), the *manipulation check* (reward +0.01), and *guard* vs *language gate*. This costs about 6 lines and removes most first-read confusion.
3. **Add a one-table study map in Sec. 4.** It should give one row per study: scale (policy/reward arms), generalization, fresh margin test, strengthening (main/second-family), recipe, Gujarati follow-up and third seed. Columns: policies, rewards, directions, #runs, what it tests, fully prospective (yes/partly), section. Then refer to studies only by these names.
4. **Put the hack-call evidence side by side once.** Extend Table 2 with the two strengthening rows (safe 24/27 and 42/43; hack 8/44 and 1/6). Add a sentence to Sec. 7 saying that Table 3's hack recall of 1.00 rests on 6 positives from pre-strengthening tasks, and that hack precision drops sharply in Sec. 8. Reconcile the 10 / 20 / 22 abstention counts.
5. **Say plainly what the audit buys, given that C5 ≈ C3.** Add one sentence to the Sec. 9 "Guarding everything" paragraph and to the Conclusion. For example: here the audit's practical contribution is (a) the safe calls, which let one train on an unguarded reward with confidence where guards would be costly, and (b) the vulnerability list, which explains *which* guard mattered (e.g., over-translation in Gujarati, where a gate is blind). Guard *selection* itself did not matter in this setting. The Limitations section says this already ("Guard selectivity did not matter here"). The abstract and Conclusion should say it too.
6. **Define C1–C5 in a small table (or a bullet list) before any contrast**, and introduce C5 at the same time, marked "frozen later". Move the description of the guard mechanism (one line from Table 6) into Sec. 9.
7. **Fix the abstract's safe-call numbers.** Either add "(all 7 failures from one truncation indicator that also flags clean-ups)" to the 27/34, or report the strengthening main-study 24/27 alongside it.
8. **Remove the TODOs and the "TypesEarly" leak, and check Table 1 values,** before any reviewer sees the draft.

## Recommendation Impact

Purely on clarity, I would currently rate this as hard to follow on a first read. A non-specialist reviewer is likely to come away with "safe calls work, hack calls don't, and guarding everything is as good". They may then underrate the contribution, or read the paper as contradicting itself. Edits 1–5 need no new experiments, fit in roughly the same page budget (the study-map table can replace prose in Secs. 4–8), and would materially raise a reviewer's confidence and soundness scores. The open TODOs (human evaluation, ethics) would by themselves draw a desk-reject-style comment, and must be resolved or removed.

## Minor (at most 3 bullets)

- Figure 1's legend labels points like "XCOMET-XL 7B ja". Use "Qwen2.5-7B" and "en→ja" consistently with the text. Also say in the caption why only 96 tasks appear, rather than leaving that to Appendix B.
- Table 5's per-seed format ("99/100", "2/1") is easy to misread as fractions. Use "99, 100" or two subcolumns.
- "Wilson 95% lower bound" is given for some counts but not others (e.g., the 4/4 hack calls in Sec. 6, and 8/44). Report it for every headline proportion, or for none.
