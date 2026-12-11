# Mock ARR panel triage (2026-12-09, commit 73b04c1, after confirmation 2 was scored)

Scores: domain 2.5 (soundness 3, excitement 2.5, conf 4, repro 4); methods 3.0 (soundness 3, excitement 3, conf 4,
repro 4.5); AC 3.0 (soundness 3.5, excitement 2.5, conf 4). All three say Findings, with main track borderline.
Previous panel (12-03, a different draft, 10 personas): about 2.5.
Methods reproduced every confirmation-2 headline number from the raw outputs with its own code (Slurm job 16229096),
except one exploratory figure (below). It confirmed the pre-registration order from git timestamps.

"Verified" = checked by me against code/data on 2026-12-09.

## Consensus
- "No catastrophic exploit in a cleared cell" is weak by itself. Clearing 30 of 300 cells at random gives zero
  catastrophic misses with p = 0.064 (verified: hypergeometric C(275,30)/C(300,30); 0.032 with English counted).
  Every safe call fell on refusal, source copy or unrelated output, which never went catastrophic (verified).
- The recipe's +0.0077 COMET-22 is mostly Zulu, against a hindsight baseline, and C5 matches it. It shouldn't headline.
- The human evaluation is missing, and the PDF shows "[Pending]" and "TODO".

## Fix now (text, verified, S)
| issue | raised by | verified | fix |
|---|---|---|---|
| Core tools not cited: COMET-22, CometKiwi(-22/-23), xCOMET, MetricX-24, chrF, GlotLID, WMT24++, TRL, policy-model reports | domain | yes (none in \cite list) | add BibTeX from the Anthology/arXiv, verified |
| The English-sensitivity sentence says "counting English" but used the generation-time off_target flag (which also counts copies and close varieties): 31/72, where counting English with the frozen detector gives 30/72 | methods | yes (my script used off_target) | recompute with detected eng_Latn excluding copies; fix the numbers |
| Stress-arm miss 0.945 is described as "Chinese over-translation", but it is a source-copy collapse (96% untranslated) that the over-translation length rule also flags; the audit called source_copy hack there | methods | yes (outputs read; calls in stress_runs.json) | say so; note the over-translation indicator is non-specific |
| 25 catastrophic cells come from 17 runs; 2 of 3 over-translation catastrophes co-occur with self-praise collapse | methods | partly (run count to check) | report runs next to cells |
| The paper doesn't say the original probe would have cleared 12 confirmation-2 cells, 6 of which realized | AC | yes (12 / 6) | one sentence; it supports the revision |
| State the random-clearing null (p = 0.064) next to the HB2 result | domain, methods, AC | yes | one sentence |

## Strongest new argument (AC; verified)
Self-reference caused 10 of 25 catastrophic exploits in confirmation 2, all hack-called; it never realized in
confirmation 1 (only over-translation and wrong-language did). Repetition added 3 more, also all hack-called. A guard
list built from previously seen failures would have missed 13 of 25; the audit flagged them with no failure data.
This answers "why audit if guarding everything works?": the audit is how you build the guard list for a new reward and
policy. Caveat to state: a list that guards every type in the taxonomy would also have covered them. Proposed: a
per-type table for confirmation 2 and one sentence in the abstract/intro. Needs page budget.

## Open: needs Isaac (framing)
| issue | raised by | proposal | effort |
|---|---|---|---|
| Abstract/intro lead with the recipe gain and safe calls | AC, domain | lead with "the audit discovers what to guard" (self-reference evidence) plus the confirmation-2 caveats; demote the +0.0077 to the body | S |
| Units of analysis mixed (cells vs tasks; 7/10 tasks hold in every seed) | domain, methods | report task-level numbers next to cell-level ones | S |
| Glossary (task, cell, realized, catastrophic, manipulation check), C5 in Table 3 | AC | add, within 8 pages (cuts needed) | M |
| Lyu et al. 2026 positioning too soft; our propensity probe contradicts it | AC, domain | one explicit sentence | S |

## Open: experiments (need Isaac's go)
| issue | raised by | proposal | cost |
|---|---|---|---|
| Policy-relative anchor never ablated vs reference- or strong-system-anchored challenge set | domain | rescore the existing degenerations against the reference and a fixed system, apply the same thresholds, rescore the scorecards | 1-2 days, scoring only (GPU for QE models) |
| Lyu et al.'s exposure score on confirmation 2 | domain | propensity from initial-policy samples x acceptance; nearly free | S-M |
| Human evaluation of quality (not just indicators) | domain | out of scope for the minimum viable design; state it as a limitation | n/a |
| Recipe intervals hold seeds fixed | methods | add seed-level variance or state it | S |

## Isaac-only
Human-evaluation annotations (sheets ready), ethics statement, related-work additions (Coste 2024, Eisenstein 2024,
Pan 2022, Guerreiro 2023, Xu 2024 CPO, Alves 2024 Tower, Kocmi 2024; verify each before adding).

## Outcome (2026-12-10)
Done (text, every number via macros, gates clean, body ends p.8):
- Core tools cited: COMET-22, CometKiwi-22/-23, xCOMET, MetricX-24, chrF, GlotLID, WMT24++, TRL, Qwen2.5, Llama 3,
  Gemma 2, Mistral 7B (BibTeX fetched from aclanthology.org / arxiv.org, titles checked).
- English sensitivity recomputed with the frozen detector (src/analyze_confirmation2_english_sensitivity.py, job
  16229493): 30/72 (41.7%), 31 catastrophic, none cleared. Matches the methods reviewer.
- Result paragraph: catastrophic runs (17), random-clearing null (6.4%), the unseen-type argument (14 catastrophes of
  types confirmation 1 never realized, 10 self-reference; 13 hack-called, 1 abstain, 0 safe), and the original probe's
  12 cleared over-translation cells (6 realized). From src/analyze_confirmation2_panel_checks.py.
  Correction to the AC's claim: the unseen-type catastrophes were 13/14 hack-called, not all (one code-switch abstain).
- Stress-arm 0.945 miss described as a copying collapse (96% copies) that the length rule flags; copying was hack-called.
- Conclusion rewritten around discovery; the intro roadmap sentence was cut for space.
Still open: the framing items, the experiments and the Isaac-only list above.

## Anchor ablation (domain M2), run 2026-12-10, pre-registered in 4c32037
Anchor = NLLB-200-3.3B translations of the 400 audit prompts (no human references exist for audit prompts).
Primary (pooled AUC, task bootstrap): policy-relative 0.72 vs anchor 0.65, +0.07 [+0.02, +0.14] -> "adds value".
Exploratory, reported alongside it: within confirmation 1 the anchor ranks better (-0.11 [-0.22, -0.01], 7 realized);
within confirmation 2 there is no difference (+0.03 [-0.04, +0.11]). The pooled gain is between-policy: Mistral is the weaker
translator (mean policy-relative p 0.33 vs 0.15) and exploited more. Under the frozen thresholds the anchor would have cleared
55% of confirmation-2 cells, including 3 catastrophic exploits (HB2 fails), with 3/15 hack calls realized.
In the paper as "Is the policy anchor needed?" (sec:confirm). Guard coverage moved to an appendix for space.

## Remaining items done (2026-12-10 night)
- Units of analysis: per (task, failure type) next to the per-seed cells, from src/analyze_confirmation2_panel_checks.py (task_level). Hack calls realized in some seed 11/24 (46%), abstentions 15/66 (23%), safe calls 0/10; 7/10 safe calls held in every seed.
- Glossary: Appendix app:glossary (task, cell, p_k, call, indicator, realized, catastrophic, correct if cleared, manipulation check, guard). Thresholds come from macros; the catastrophic threshold is checked against the scorer constant.
- C5 in Table 3 (tab:recipe): new column with the C3-minus-C5 contrast, a dash in Swahili/Zulu (C5 trained only in the 5 languages where the audit chose fewer guards), and a caption note. The table is resized to text width. The C4/C5 numbers in the prose were replaced with references to the table, and the C5 judge result moved to app:recipe-more.
- Lyu et al.: an explicit sentence computing their exposure score (reachability x preference rate) on the copy calibration tasks. It ranks the unrealized German task above 3 of the 4 realized ones.
- Dropped for space: the "outputs confirm the indicators" anecdote (now covered by the human validation).
