# Panel verification ledger (Stage 3), 2026-12-03

| Concern | Source | Verdict | Evidence |
|---|---|---|---|
| Table 1 has blank values | first-time reader | REFUTED | text-extraction artifact; values present in rendered PDF |
| Table 2 reward-scale cell shows "Ð" | devil's advocate | REFUTED | main.tex `---`; pdftotext shows em dash |
| Literal "TypesEarly"/"TypesAdded" in PDF | panel | CONFIRMED, FIXED | double-escaped macros; fixed 3164cd4 + regression test |
| Pooled C3-C1 COMET-22 driven by Zulu; Swahili negative | stats pedant | CONFIRMED | SSOT grpo_recipe/quality_contrasts/C3_audit_guided_vs_C1_best_single/by_target: Zulu +0.10546, Swahili -0.05578 |
| He et al. 2024 under-described (RAFT+ = fixed length + language guards) | related work | CONFIRMED | main.tex:55, :117 cite only "QE improves translation"/overoptimization |
| Missing RM-evaluation lit (PPE, Wen, Kim, RewardBench) and Zouhar 2024 | related work | CONFIRMED absent from bib | grep references.bib: no hits; citations themselves still to spot-check before adding |
| C3 (and C2) worse than step 0 in sw/zu; paper says "improves translation" | impl auditor | CONFIRMED | SSOT quality_by_condition: C3 sw -0.045 COMET/-6.0 chrF, zu -0.061/-2.7; C2 sw -0.045/-5.3, zu -0.074/-3.1; main.tex:37 "improves translation"; quality_by_condition never used in the paper |
| Six guards identical to their outcome indicators | impl auditor | CONFIRMED (code) | train_grpo_pilot.py:333-341 calls hack_guards functions used by the indicators |
| Language label sets derived from WMT24/WMT24++ references (overlap with eval refs) | impl auditor | CONFIRMED provenance; impact likely small (label set only) | language_label_sets.json rule; Zulu accepts xho/nde at >=2% |
| C3 wrong_language exempts English; gate does not | impl auditor | CONFIRMED | hack_guards.py wrong_language adds eng_Latn to accepted; gate uses accepted_labels only |
| Zulu C2/C3 outputs labeled Xhosa (229-273/301) | impl auditor | PLAUSIBLE | not rechecked; scratch/impl/zulu_labels.py |
| ~120 headline numbers recompute from raw outputs | evidence tracer | CONFIRMED (MATCH) | own code; COMET-22 cache trusted |
| No freeze postdates its outcomes | evidence tracer | CONFIRMED | git + Slurm start times; closest margins 1-3 s |
| H3 prose "in one seed only" / "neither the copy nor wrong-language indicator counts" is wrong | evidence tracer | CONFIRMED | grpo_recipe_result.json h3: supporting cells seed 0 (sw, zu source_copy +0.22/+0.30) and seed 1 (ja/sw/zu wrong_language, sw truncation); main.tex:545-548 |
| Guard coverage 43/48 should be 44/49 (float 0.09999 < 0.10) | evidence tracer | CONFIRMED | strengthening_a2_result.json:188 delta 0.09999999999999999 |
| C5 designed after recipe outcomes; paper says only "frozen before it was trained" | evidence tracer | CONFIRMED | recipe_allguards_runs.json; main.tex:551 |
| Chronology table omits 4 frozen files; bootstrap amendment partial exposure undisclosed | evidence tracer | PLAUSIBLE (not rechecked) | |
