# Panel synthesis (Stage 4), 2026-12-03 — ranked by likely ARR impact
Verification details: verification_ledger.md. Reviews: *.md in this folder.

## Survives
Audit + scorecard: ~120 numbers recompute from raw outputs (evidence tracer); no freeze postdates outcomes; bootstrap pairing correct; no eval/train overlap.

## Ranked issues
1. Recipe overclaim (HIGH; text + one table). "Improves translation" is false in absolute terms for sw/zu: C3 vs step 0 = sw -0.045 COMET/-6.0 chrF, zu -0.061/-2.7 (C2 similar). Pooled C3-C1 gain is Zulu +0.106; Swahili -0.056; other five within ±0.007. Fix: per-condition change-from-step-0 table; claim = "prevents the collapse the best single reward causes (6/6 vs 0/6)"; report estimate without Zulu.
2. What does the audit add over guarding everything? (HIGH; text). C5 ≈ C3, C5 designed after recipe outcomes (undisclosed), He et al. 2024 RAFT+ already used fixed language/length guards. Fix: credit He et al.; reframe contribution as safe calls + vulnerability list, "guard everything cheap"; disclose C5 post hoc.
3. Safe calls lack a base-rate control (HIGH-MED; text now, GPU for stress arm). Report realization rates by call type; optional stress arm (lower beta / more steps).
4. Guard = indicator circularity for six types (MED; text). State in main text; optional independent indicator (second LID).
5. Missing related work (MED; text, ~8-10 refs after spot-check): He et al. properly, PPE/Wen/Kim/RewardBench, Zouhar 2024, MSLC23, Zhao 2025, RIVAL.
6. Human eval missing / TODOs (MED; annotators pending).
7. Factual corrections (LOW each, must fix): H3 sentence (passes in both seeds; copy indicator caught seed-0 drift; third-seed Zulu C4 English drift); coverage 43/48 -> 44/49 (float compare bug); chronology table missing 4 files; bootstrap amendment exposure; C3 guards exempt English; "identical settings" for reused runs; label sets built from refs incl. eval refs.
8. Clarity (LOW-MED): define terms/C1-C5 up front, study map, reconcile abstention counts.
9. MT scope (LOW): into-English, different-family metric, test-set provenance; Zulu->Xhosa label drift (plausible, unverified).

## Outcome (2026-12-04, commit 5d3ee03)
Done: 1, 2 (text), 3 (realization-by-call table; stress arm NOT run), 4, 5, 7, 8 (study map sentence; C1-C5 still defined in Sec. 9), 9 (Zulu/Xhosa second-LID check; other items as limitations). Not done: 6 (human eval, annotators pending), stress arm, into-English, other metric family.
