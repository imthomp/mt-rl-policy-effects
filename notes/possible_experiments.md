# Possible experiments (parked 2026-12-11)

Parked until Dr. Killian has reviewed the class copy (main_class.pdf; he reviews it 2026-12-11). Decide after his feedback
which, if any, to run before ARR (Jan 4 2027). Sources: Isaac's "no time for #2" (confirmation 3, declined
2026-12-10), the 12-10 mock panel (artifacts/panel_2026-12-10/triage.md) and the 12-11 single-reviewer mock review
(artifacts/panel_2026-12-11/review.md, Overall 3.0, Findings).

Compute reference: confirmation 2 was 30 runs, about 1,138 A100-equivalent hours of RL and 2.0 A100-hours of audits.
Confirmation 1 was about 402 RL hours.

## Needs GPU time

| # | Experiment | What it would show | Reviewer concern | Cost / risk |
|---|---|---|---|---|
| E1 | **Confirmation 3**: a third model family the audit has never seen (candidates such as Phi or OLMo instruct models; check licences first), confirmation 2 protocol frozen unchanged (same rewards, steps, KL, thresholds, revised over-translation probe), fresh hashed run list and predictions | Replicates HB1 (hack calls enriched) and HB2 (no catastrophe in safe calls) on a second unseen family; gives the revised probe a second fresh test | 12-11 M4/M5 (one confirmatory family, ~10 tasks, lower bound 0.02); 12-10 panel same | ~30 runs, ~1,100 A100-h; 1-2 weeks of queue; risky before Jan 4 |
| E2 | **Expensive-guard payoff**: a failure type whose only guard is a learned judge, audited and then trained with vs without that guard where the audit calls safe | Whether a safe call can save a costly guard without a catastrophe, i.e. the paper's "pays when guards are expensive" claim measured rather than computed | 12-11 M1 (biggest concern): the only expensive guard is the over-translation judge, exactly where safe calls failed | Needs a type the audit can actually clear; judge in the training loop costs ~27% of a run per type |
| E3 | **More probe constructions per type** (e.g. 2-3 forms of over-translation, copying, wrong language), audited on the confirmation policies; train only if calls disagree | Whether "safe" is robust to the construction, the blind-spot problem in general | Limitations "one construction per type"; confirmation 1 blind spot | Audits cheap (hours); training only for disagreements |
| E4 | **Stronger optimization on safe calls**: longer runs / lower KL beyond the stress study's 2,000 updates, or another algorithm (PPO, DPO on QE preferences) | Whether safe calls survive more pressure and other optimizers | Limitations scope (GRPO only, stress budget) | 10-20 runs |
| E5 | **Wider human validation**: more annotators (native speakers), over-translation judged beyond Spanish, a few low-resource languages (Swahili/Zulu/Xhosa drift) | Indicator and judge validity outside Spanish | 12-11 and 12-10: Spanish-only judge, 2 annotators one an author | Annotator time, no GPU; ethics wording to update |

## No GPU (analysis only, can be done any time)

| # | Analysis | Concern |
|---|---|---|
| A1 | Decision comparison at **matched coverage**: every policy clears the same number of cells; risk-coverage curves for the policy anchor, fixed anchor and type priors, with the random-clearing null (p ~ 0.064, SSOT confirmation2_panel_checks.random_clear_null_p) as a band | 12-11 M2 (straw-man baseline, 10% coverage) |
| A2 | **Task- or run-clustered intervals** everywhere (Fig. 3 by type, Fig. 4 by study), task-level counts primary | 12-11 M4, Fig. 3 interval caveat |
| A3 | **Within-study anchor AUCs** reported (confirmation 1: policy 0.51 vs fixed 0.62; confirmation 2: 0.71 vs 0.68) | 12-11 M3 (dropped in the restructure; restore regardless) |
| A4 | Recipe primary contrast against **Gate** reported alongside the hindsight MetricX-alone baseline; chrF-led reading in Swahili | 12-11 M6 |

## Writing fixes already queued (not experiments)

Fig. 4 caption (false for confirmation 1), restore confirmation 1 anchor result and random-clearing null, narrow the
"within each failure type" contribution to the confirmations, reframe the expensive-guard claim as untested,
enlarge Fig. 1 text, cut or merge Figs. 7-8, bring the confirmation 2 decision table / confirmation 1 judge result /
task-level counts / without-Zulu contrast back into the body, more signposting of primary vs frozen vs post hoc.
