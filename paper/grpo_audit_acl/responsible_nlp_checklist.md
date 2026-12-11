# ARR Responsible NLP checklist: draft answers

Draft of 2026-12-10 (revised after the second mock panel), for pasting into the ARR submission form. Questions are paraphrased from
https://aclrollingreview.org/responsibleNLPresearch/ (ARR October 2024 version). Section numbers refer to
`main.pdf` as built at commit time; recheck them after any edit that adds or removes a section.
**Three items need Isaac's decision: D4, D5 wording and E1 (marked ⚑).**

## A. Every submission
- **A1. Limitations?** Yes. The Limitations section, after Section 12.
- **A2. Potential risks?** Yes. The Ethics statement: reward hacking in deployed MT can silently degrade
  translations for users who cannot check them, which is the risk the audit addresses. Two misuse paths are
  covered: the Limitations section says a safe call cannot exclude an unmodeled exploit, and Section 3
  ("Operational reading") limits what a safe call licenses.

## B. Scientific artifacts
- **B1. Cited the creators of artifacts used?** Yes. Section 4 and Appendix D (Table 8 cites every model
  and dataset).
- **B2. License or terms discussed?** Yes. Appendix D, Table 8: the license on each model or dataset card.
  OPUS-100's card states no license, which is reported as such.
- **B3. Use consistent with intended use?** Yes. Appendix D: all use was non-commercial research,
  consistent with the licenses, including the non-commercial CC BY-NC(-SA) COMET-family models and
  NLLB-200. The code, protocols and per-output records in the supplementary material are for research on reward
  auditing.
- **B4. Personal information or offensive content?** Yes. Appendix D: evaluation sources are public WMT
  test data whose social-media items already replace user names with placeholders. We did no further
  anonymization and redistribute no source text beyond short examples. Model outputs can contain degenerate
  or invented text (e.g. boilerplate, self-praise), but not personal data.
- **B5. Documentation of artifacts?** Yes. Section 4 (evaluation sources), Sections 6–8 (the policies,
  rewards and translation directions of each study), Table 1 (settings), Appendix A (failure types and
  indicators), Appendix D (artifacts and licenses).
- **B6. Statistics (counts, splits)?** Yes. Table 1 (training prompts with their length filter, audit
  prompts per task, evaluation sources per direction); Sections 5–10 (run and cell counts for every
  study).

## C. Computational experiments
- **C1. Parameters, compute budget, infrastructure?** Yes. Model sizes are in the model names (Section 4,
  Table 8). The Compute section (after the Ethics statement) gives GPU types and the training GPU-hours of
  the scale study, the corrected rerun grid and both confirmations; Section 9 gives audit versus RL compute.
  The generalization, strengthening, stress and recipe studies' hours are not totaled in the paper. If a
  single total is wanted, add it to `results/cost_analysis.json` first.
- **C2. Experimental setup and hyperparameters?** Yes. Table 1 lists the frozen training and audit
  settings, including the stress and confirmation updates, KL and LoRA settings and the training-prompt
  set. Per-study variations, such as the strengthening study's policies, are in the hashed protocol files
  in the supplementary material. There was no hyperparameter search: settings were fixed before each
  study (Section 4, "Freezing procedure"; Appendix L).
- **C3. Descriptive statistics, error bars, single vs. multiple runs?** Yes. Seeds per study are stated
  (Sections 5–10); intervals are task-level or document-cluster bootstraps and Wilson intervals, with the
  resampling unit stated in each place (e.g. Table 3 caption, Section 8).
- **C4. Packages and settings?** Yes. Appendix D, Table 8 (TRL, Transformers, PEFT, PyTorch, unbabel-comet,
  sacreBLEU, fastText, vLLM, with versions); Appendices H and J give the judge model and decoding settings;
  Appendix F ("Batch-size robustness") reports reward-model scoring at several batch sizes.

## D. Human annotators
- **D1. Full text of instructions?** Yes. Appendix E gives the instructions verbatim except logistics.
  The hint table, which uses non-Latin scripts, is in the supplementary material
  (`docs/INDICATOR_HUMAN_EVAL_GUIDE.md`). The task had no risks to disclose.
- **D2. Recruitment and payment?** Yes. Ethics statement: the annotators were an author and an unpaid
  volunteer outside the lab. Each sheet took about an hour, and no payment was offered.
- **D3. Consent?** Yes. Ethics statement: the volunteer agreed to the use of her labels. The annotated
  texts are machine outputs of public test sources, so no third-party personal data is involved.
- ⚑ **D4. Ethics review board?** No. *Draft justification:* "The annotators judged machine translations
  of public test sources; no information about the annotators was collected beyond their labels, one
  annotator is an author and the other a volunteer who consented. We did not seek ethics-board review." —
  **Isaac: confirm this is accurate, or check with BYU's IRB whether a determination is expected.**
- ⚑ **D5. Annotator demographics?** Yes (partly). Section 11: two second-language Spanish readers, one an
  author. *Draft justification for not reporting more:* "With two annotators, further demographic
  detail would identify the volunteer." — **Isaac: confirm, or add country if you want.**

## E. AI assistants
- ⚑ **E1. AI assistant use?** Yes. *Draft (paste into the form; ARR allows the elaboration in the
  checklist itself):* "We used an AI coding and writing assistant (Claude, Anthropic) to implement and
  test analysis scripts, launch and monitor experiments, and draft and edit text, under the author's
  direction. The author made all design decisions, froze every protocol, and reviewed every number,
  claim and line of text; all numbers are generated from the experiment records by code." —
  **Isaac: this must match your own account of how you worked; edit freely. ACL policy requires that
  AI tools are not listed as authors, and that the authors take full responsibility for the content.**
