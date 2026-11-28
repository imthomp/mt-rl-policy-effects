# Recipe human evaluation: study-team notes

Never send this file, a system key, hypotheses, or condition names to annotators. Each annotator receives only their assigned blinded sheet, the practice sheet, and `RECIPE_HUMAN_EVAL_ANNOTATOR_GUIDE.md`.

The frozen design is `results/recipe_human_eval_plan.json`. Two native Spanish and two native Chinese annotators rate the same source/condition blocks, with independently randomized candidate order. Training seeds are balanced within block and paired across conditions for a source.

Do not generate or modify sheets based on recipe outcomes. Do not replace sources because outputs look difficult, identical, bad, or uninteresting. Exact duplicate outputs are merged mechanically.

Record anonymous annotator ID, native language, English proficiency, author status, dates, missingness, and technical problems. If an author annotates, disclose that and preserve the independent annotator's scores separately.

The primary analysis averages both annotators for each candidate and bootstraps paired documents. Report Spanish and Chinese separately before supplementary pooling; the pooled analysis resamples English sources, so both languages of a source stay together (results/recipe_human_eval_amendment_1.json). Pooling does not add independent sources: each pair of conditions still rests on 40 English sources. Hidden repeats assess consistency only; never silently exclude annotators or items.
