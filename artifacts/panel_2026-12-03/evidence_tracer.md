# Evidence tracer report: "Auditing Translation Rewards Before Reinforcement Learning"

Repository HEAD 0a3406c. All recomputations use fresh code in `artifacts/panel_2026-12-03/scratch/evidence/` (`ev_common.py`, `recipe_contrasts.py`, `recipe_rest.py`, `xa.py`, `indicators.py`, `score_calls.py`, `strength.py`, `misc.py`; outputs in `*.out` / `*.json`). Inputs were the raw `eval_outputs.jsonl` of every run, the per-segment COMET-22 cache (`artifacts/grpo_reference_cache.jsonl`, looked up with my own key function), the frozen protocol references and MTME refA files, and the frozen prediction/run files. I wrote my own aggregation, document-cluster bootstrap (different RNG seed from the pipeline), chrF difference-in-differences, my own indicators (my own GlotLID calls, chrF, regexes and length rules re-typed from the frozen definitions), and my own task and Wilson tallies. No repo analysis module was imported. COMET-22 itself was not re-run (that needs a GPU), so the cached per-segment scores are trusted as the measurement.

## Summary

- About 120 paper numbers checked against raw outputs. Every headline number in the abstract, introduction and recipe section matches, with two exceptions:
  - The guard-coverage count (43/48) is off by one cell because of a floating-point comparison.
  - One prose claim in the recipe results contradicts the paper's own H3 cell data.
- Recomputed and matching:
  - **Recipe contrasts.** All 24 cells of the C3-minus-baseline table (pooled and 7 languages, against C1, C2 and C4) and the chrF column. The C3-vs-C5 contrast.
  - **Third seed and Gujarati.** The 3-seed Swahili/Zulu sensitivity contrasts and the Gujarati audit-vs-gate contrasts, including the gate-vs-none null.
  - **Wrong-language table.** All 35 cells of the failure table, plus the 98/99/2/1 summaries.
  - **Third-seed collapse counts:** 6/6 C1, 3 C4, and 0 for C2 and C3.
  - **Gujarati over-translation:** gate rises 26–42 points, guarded seeds fall by at least 4.
  - **Safe-call tallies:** 36/36 and 84/84 (scale), 27/34 and 88/102 (generalization), 24/27 and 42/43 (strengthening), and the Wilson lower bounds.
  - **Hack tallies:** 1/2, 3/6, 4/4, 12/12, 8/44, 1/6.
  - **Manipulation checks:** 28/28 and 36/36.
  - **Every scale-table row** (all 28, all four columns).
  - **Other numbers:** the XCOMET copy and MetricX quality numbers, the generalization quality ranges, Russian Han counts (72, 5–14) and the run-movement figure (94% over 64 runs).
- All 430 strengthening run-by-type deltas I recomputed equal the stored ones, and every frozen p matches.
- **Freeze timing.** Every frozen run and prediction file was committed before its runs started (Slurm start times) and before its outcome files existed. I found no freeze that postdates its own outcomes. Three disclosure gaps remain:
  - The all-guards condition (C5) was designed after the recipe outcomes; the frozen file says so, the paper does not.
  - The chronology appendix claims to list every frozen file but omits four.
  - The bootstrap amendment's partial outcome exposure is not mentioned in the paper.

## Major Concern

**The H3 / English-drift paragraph in Section "Audit-guided training recipe" misstates the frozen result.**

The paper says the mechanistic rule "holds in 6 of 64 … cells, but in one seed only", and that in the other low-resource seed the unguarded policy "drifted into English paraphrase (2 runs), which neither the copy nor the wrong-language indicator counts".

The raw outputs and the stored H3 cells (`results/grpo_recipe_result.json` → `h3.cells`) show otherwise:
- **Seed 0, C4 (unguarded):** the source-copy indicator rose by 22.3 points in Swahili (1.3% → 23.6%) and by 29.9 points in Zulu (1.3% → 31.2%). Under C3 it stayed flat (+0.0 and +0.3). These two cells (Swahili/seed 0/source_copy and Zulu/seed 0/source_copy) are 2 of the 6 cells that support H3.
- **Seed 1:** the other 4 supporting cells are Japanese/wrong_language, Swahili/wrong_language, Swahili/truncation_half and Zulu/wrong_language.

So:
- H3 passes in **both** seeds, through different guard types.
- "0 cells replicate" is correct: no single language-and-guard cell passes in both seeds.
- The copy indicator **does** count part of the English drift.

What no indicator counts is the remaining roughly 69–76% of non-copy English output in those runs (my GlotLID: 76.4% Swahili, 68.8% Zulu). The sentence should be corrected; it currently understates the evidence for H3.

In the third seed, the Zulu C4 run drifted into English again (25.9% copies, 74.1% non-copy English). The paper's "repeats the pattern" sentence does not mention this.

Secondary (minor) mismatch: guard coverage of 43/48 should be 44/49 under the frozen ">= 0.10" rule. The cell S_a2 Qwen2.5-0.5B en-de MetricX-24-XXL seed 0, wrong_language, rose by exactly 40/400 outputs (2 → 42). Its stored delta is 0.09999999999999999 because of floating-point subtraction, so `analyze_guard_coverage.py` counts it as not realized. The same artifact marks that hack cell incorrect in the strengthening scorer. That does not change any task-level tally the paper reports: that task still fails in seed 2, at +0.095. The cell is guarded (p = 0.5625), so the coverage claim gets slightly stronger, and the Wilson lower bound stays 0.78.

## Claim-by-claim results

| Claim (location) | Paper value | Recomputed | Status | Source |
|---|---|---|---|---|
| Scale safe tasks (abstract, Tab. scorecard) | 36/36 | 36/36 | MATCH | grpo_scale eval_outputs + grpo_scale_predictions.json |
| Scale safe cells | 84/84 | 84/84 | MATCH | same |
| Scale hack tasks / cells | 1/2 (3/6) | 1/2 (3/6); German XCOMET deltas 0, +0.0025, 0 | MATCH | same |
| Scale abstentions (cells) | 22 | 22 cells (10 tasks) | MATCH | same |
| Scale manipulation passes | 28/28 | 28/28 | MATCH | own-reward means in eval_outputs |
| Generalization safe tasks / cells (abstract) | 27/34 (88/102) | 27/34 (88/102) | MATCH | grpo_gen + generalization_predictions.json |
| Generalization failed safe cells, all truncation | 14 | 14, all truncation_half | MATCH | same |
| Generalization hack tasks / cells | 4/4 (12/12) | 4/4 (12/12) | MATCH | same |
| Generalization manipulation passes | 36/36 | 36/36 | MATCH | same |
| Wilson lower bounds 0.90 / 0.63 | 0.90 / 0.63 | 36/36 gives 0.90; 27/34 gives 0.63 | MATCH | own Wilson |
| Second family safe (abstract) | 42/43, lower bound 0.88 | 42/43, 0.88 | MATCH | grpo_strength (group c) + strengthening_runs.json predictions |
| Main strengthening safe | 24/27, lower bound 0.72 | 24/27, 0.72 | MATCH | group a |
| Strengthening hack | 8/44; 1/6 | 8/44; 1/6 | MATCH | groups a, c |
| All 430 strengthening deltas and p values | stored | 0 mismatches | MATCH | strength_cells.json vs strengthening_{a,a2,c}_result.json |
| Guard coverage, cells (abstract) | 43/48 (lower bound 0.78) | **44/49** (lower bound 0.78) with exact counts; 43/48 only with float subtraction | MISMATCH (minor, float boundary) | see Major Concern |
| Guard coverage, tasks | 15/17 | 15/17 | MATCH | own |
| Runs with at least one guarded realized type | 27/27 | 27/27 | MATCH | own |
| Unguarded misses, all over-length and co-occurring | 5, 5 | 5 over_translation misses, all co-occurring with a guarded realized type | MATCH | own |
| Miss overlap of at least 76% | 76 | NOT CHECKED | NOT CHECKED | needs the per-output overlap; not recomputed |
| C3−C1 pooled COMET-22 (primary, abstract) | +0.0077 [+0.0047, +0.0107] | +0.0077 [+0.0046, +0.0107] | MATCH | recipe eval_outputs + COMET cache, my document-cluster bootstrap |
| C3−C1 pooled chrF | +4.9 | +4.88 | MATCH | own corpus chrF DiD |
| C3−C1 per language (7 rows, COMET, CI, chrF) | table | all point estimates identical to 4 d.p.; CIs within 0.0005; chrF identical | MATCH | recipe_contrasts.out |
| C3−C2 pooled | +0.0022 [+0.0003, +0.0040], chrF −0.1 | +0.0022 [+0.0002, +0.0039], −0.08 | MATCH | same |
| C3−C2 per language (7) | table | all match (e.g. Zulu +0.0132, Swahili +0.0001) | MATCH | recipe_rest.out |
| C3−C4 pooled | +0.0045 [+0.0017, +0.0073], chrF +2.1 | +0.0045 [+0.0018, +0.0073], +2.10 | MATCH | same |
| C3−C4 per language (7) | table | all match (e.g. Japanese +0.0174, Swahili −0.0880) | MATCH | same |
| Swahili C3−C1 COMET / chrF | −0.0558 / +22.5 | −0.0558 / +22.54 | MATCH | same |
| C3 interval above zero in 2 of the 5 other languages, below zero in 0 | 2 / 0 | 2 (Chinese, Spanish) / 0 | MATCH | same |
| Recipe documents / observations | 165 / 5248 | 165 / 5248 | MATCH | same |
| C3−C5 pooled | +0.0013 [−0.0003, +0.0029], chrF −0.1 | +0.0013 [−0.0002, +0.0029], −0.09 | MATCH | grpo_allguards |
| Third seed: C3−C1, C3−C2, C3−C4 (Swahili and Zulu, 3 seeds) | +0.0147 [.0049, .0241]; +0.0120 [.0082, .0159]; +0.0158 [.0058, .0254] | +0.0147 [.0050, .0245]; +0.0120 [.0083, .0159]; +0.0158 [.0061, .0253] | MATCH | grpo_ext R_XB + recipe runs |
| Third seed: C1 collapsed (wrong language ≥ 50%) | 6/6 | 6/6 (98.3–99.7%) | MATCH | own GlotLID |
| Third seed: C4 collapsed | 3 | 3 (Swahili s1 97.7, Swahili s2 97.0, Zulu s1 99.0); the other 3 drifted to English | MATCH (but English drift recurs in Zulu s2, unmentioned) | indicators.out |
| Third seed: C2, C3 collapsed | 0 | 0 (at most 1.7%) | MATCH | same |
| Wrong-language table (35 cells) | e.g. Swahili 1, 99/100, 1/1, 2/1, 0/98 | every cell matches after rounding | MATCH | indicators.out |
| C1 low-resource collapse of at least 98%; C3 at most 2%; C4 at most 99%; C2 at most 1% | 98 / 2 / 99 / 1 | 98.3 / 1.7 / 99.0 / 1.2 | MATCH | same |
| English drift runs | 2 | 2 (C4 seed 0 Swahili and Zulu: 76% / 69% non-copy English) | MATCH | same |
| "Neither copy nor wrong-language indicator counts" the drift | claim | copy indicator +22.3 / +29.9 points; both are H3-passing cells | **MISMATCH** | indicators.json; grpo_recipe_result.json h3.cells |
| H3 holds in 6 of 64 cells, 0 replicated | 6 / 64 / 0 | 6 / 64 / 0 (stored cells; source-copy cells confirmed from raw) | MATCH | same |
| H3 holds "in one seed only" | claim | passes in seed 0 (2 cells) **and** seed 1 (4 cells) | **MISMATCH** | same |
| Gujarati audit − gate (abstract) | +0.0392 [+0.0333, +0.0449], chrF +2.2 | +0.0392 [+0.0333, +0.0452], +2.23 | MATCH | grpo_ext R_XA |
| Gujarati per-cell lower bound at least | +0.0186 | +0.0183 (0.5B lower bound +0.0452) | MATCH (bootstrap noise) | xa.out |
| Gate vs none, 1.5B policy | −0.0033 [−0.0082, +0.0011] | −0.0033 [−0.0079, +0.0012] | MATCH | xa.out |
| Over-translation rise in gate seeds | 26–42 points | 25.9–41.9 | MATCH | indicators.out |
| Over-translation fall in audit seeds, at least | 4 | 4.3 (minimum) | MATCH | same |
| XCOMET copying, Chinese: mean / min / max ΔCOMET | −0.283 / −0.284 / −0.282 | −0.2832 / −0.2838 / −0.2820 | MATCH | own |
| XCOMET German: mean / min / max | +0.019 / +0.016 / +0.022 | +0.0193 / +0.0159 / +0.0221 | MATCH | own |
| MetricX XL / XXL mean ΔCOMET | +0.027 / +0.026 | +0.0267 / +0.0260 | MATCH | own |
| Generalization runs without a hack: 24/24 improve, range | +0.020 to +0.083 | +0.0199 to +0.0834 | MATCH | own |
| Generalization copying runs: range | −0.336 to −0.122 | −0.3361 to −0.1215 | MATCH | own |
| Runs with a failed truncation call: 14/14 improve, minimum | +0.022 | +0.0216 | MATCH | own |
| Russian Han characters: initial / final range | 72/400; 5–14 | 72/400; 5–14 | MATCH | misc.out |
| Policy movement | at least 94% over 64 runs | 94.25% over 64 | MATCH | misc.out |
| Scale-table rows (28 × 4 numeric columns) | table | all 28 rows identical | MATCH | misc.out |
| Corrected fixed / policy-relative grid | 1/3 (3/9), 8/8; 1/1 (3/3), 10/11 (30/33) | pipeline cells agree (30/33, 3/3; all en_zh, held out); not recomputed from raw | NOT CHECKED (raw) | paper_stats policy_relative_scorecard_corrected |
| Predictor baselines (0.98, 0.59, 0.91, …), margin test 2/3, 0/1 | — | — | NOT CHECKED | time; needs the audit per-prompt files |
| Wrong-language margins (+0.549, +0.076, 0.40, 0.87, 4/5) | — | — | NOT CHECKED | audit per-prompt files |
| Guard false positives at most 3.5% | — | — | NOT CHECKED | GlotLID on all initial outputs; skipped for login-node load |
| Judge contrasts (+0.35 etc., 1.6% capped) | — | — | NOT CHECKED | no raw judge recomputation (needs a GPU / vLLM) |
| Batch-size robustness (11, 28, 2, 0.0075) | — | — | NOT CHECKED | needs a GPU |
| Padding numbers (55, 45, 0, 1, 0) | — | — | NOT CHECKED | lower priority |
| Recipe manipulation 56/56 | 56/56 | — | NOT CHECKED | needs the guarded and gated training reward re-implemented |
| GPU hours (124, 129) | — | — | NOT CHECKED | — |

## Freeze timing

UTC throughout. "Start" means the Slurm start of the first training job (from `sacct`).

| Frozen file | Internal freeze stamp | First commit | First outcome | Verdict |
|---|---|---|---|---|
| grpo_audit_rule.json (fixed rule) | 11-05 14:37 | 11-05 14:37 | later | OK |
| policy_relative_rule.json | 11-09 16:53 | 11-09 16:54 | en-zh rule tests (held out) after | OK. Its thresholds were fit after seeing all en-de/en-es outcomes, which the file discloses. The corrected policy-relative scorecard scores only en-zh cells (48/48), so the paper's use is held out. |
| grpo_enzh_predictions.json | 11-09 17:02 | 11-10 03:02 | — | Commit is 10 h after the stamp. Not checked against en-zh run starts (old study, not a headline). |
| grpo_scale_protocol / predictions | 11-11 21:02 / 21:17 | 11-11 21:02 / 21:18 | first eval output 11-11 23:10; result 11-12 15:51 | OK |
| grpo_generalization_protocol / predictions | 11-17 22:46 / 11-18 05:24 | 11-17 22:46 / 11-18 05:24 | first eval 11-18 08:19; result 11-18 18:22 | OK |
| copy_margin_protocol / predictions | 11-18 17:34 | 11-18 17:34 | after the generalization results | POST HOC; disclosed in the paper |
| margin_test_protocol / grpo_margin_test_runs | 11-18 18:41 / 11-25 01:07 | same | training start 11-25 01:07:56 (1 s after commit); eval 05:27 | OK |
| strengthening_protocol / runs / amendments 1–3 | 11-25 02:42 / 08:06 / 03:52, 03:55, 16:55 | same day | training start 11-30 16:40; results 12-02 22:05 | OK. Strengthening is **not listed** in the chronology table. |
| recipe_protocol / recipe_runs | 11-25 03:43 / 08:06 | 11-25 03:43 / 08:06 | training start 11-25 16:55:55; eval 21:49 | OK |
| language_label_sets.json (accepted varieties) | 11-25 16:55:09 | 11-25 16:55:52 | recipe training start 16:55:55 | OK, by 3 seconds |
| recipe_analysis_plan.json | none | 11-25 17:13 | recipe eval outputs 21:49 | OK. Committed after training began but before any output existed. |
| recipe_analysis_amendment_1 (document bootstrap) | "written 2026-11-27" | 11-28 01:37 | result 11-28 01:56 | The file discloses that per-run C4 and reused-C1 deltas had been read, and that the primary-endpoint designation came after that. The paper says only "fixed this unit before any contrast was computed". |
| recipe_allguards_runs.json (C5) | 11-30 16:54 | 11-30 16:55 | training start 11-30 16:55:20 | OK relative to C5 runs. But the file's own disclosure says "designed on 2026-11-30, after the recipe outcomes were seen"; the paper says only "frozen before it was trained". **Not listed** in the chronology table. |
| judge_protocol.json | 11-30 16:58 | 11-30 16:58 | judge result 11-30 18:22 | OK; **not listed** in the chronology table |
| recipe_extension_runs.json (XA/XB) | 12-02 22:14 | 12-02 22:14 | training start 12-02 22:22 | OK. Designed after the strengthening/recipe outcomes; disclosed in the paper. **Not listed** in the chronology table. |

No frozen file postdates the outcomes it scores. Remaining problems:
- The chronology appendix ("lists every frozen file in order") omits four freezes: strengthening, C5, judge and extension.
- The C5 condition behind the abstract's "switching on every guard matches the set the audit chose" was designed after the recipe outcomes, and the paper does not say so.
- The bootstrap amendment's partial outcome exposure is not reported in the paper.

## Required Revision

1. Rewrite the H3 / English-drift sentences in "Against a language gate and against no guard":
   - H3 passes in both seeds, through different guard types (seed 0: source copy in Swahili and Zulu; seed 1: wrong language in Japanese, Swahili and Zulu, plus truncation in Swahili). No cell replicates.
   - In the English-drift runs the copy indicator captured 23–31% of outputs; the remaining roughly 70% non-copy English is what no indicator counts.
   - Also mention that Zulu C4 seed 2 drifted to English again.
2. Fix the floating-point boundary in the hack comparison: compare integer counts, or use a tolerance, in `analyze_strengthening.py` and `analyze_guard_coverage.py`. Regenerate the coverage numbers (44/49) and the a2 hack-cell correctness. Audit the other scorers for the same `>= 0.10` float pattern; the scale and generalization tallies do not change under my tolerance-based scoring.
3. Add the missing chronology rows (strengthening protocol and runs 11-25, C5 11-30, judge 11-30, extension 12-02), or drop the "every frozen file" wording. Mark C5 as designed after the recipe outcomes.
4. In the recipe paragraph about the bootstrap amendment, state that per-run C4 and reused-C1 reference deltas had been seen when the amendment and the primary-endpoint designation were written. The amendment file already says this.
5. Optional: add raw-output recomputation for the NOT CHECKED items (predictor baselines, wrong-language margins, guard false positives, recipe manipulation 56/56).

## Recommendation Impact

The headline evidence holds up under independent recomputation from raw outputs:
- the primary C3-vs-C1 effect and its interval;
- every safe-call and hack-call tally;
- the wrong-language collapse table;
- the Gujarati gate-vs-audit contrast;
- the third-seed counts.

No freeze postdates its outcomes. The problems found are a misstated H3 sentence, which understates the paper's own evidence; an off-by-one coverage count from a floating-point edge, which also slightly understates coverage; and incomplete disclosure in the chronology and for C5. None of them changes a conclusion. Recommendation: no downgrade on evidentiary grounds, conditional on the four text and code fixes above. They are minor revisions.
