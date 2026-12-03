# CS 401R final project report

Single-column report (NeurIPS 2024 style, `preprint` option; 4-6 pages per the course).
Numbers come from `results/paper_stats.json` through generated macros:
`../grpo_audit_acl/generated_stats.tex`, `../reward_overoptimization_acl/generated_stats.tex`, and
`generated_class.tex` (written by `src/build_class_report.py`, which also draws the three figures).

Build: `.venv/bin/python src/build_class_report.py` (from the repo root), then
`module load texlive/2024 && latexmk -pdf main.tex` here. Gates: `scripts/check_tex_numbers.py
paper/class_report/main.tex` and the reportkit prose check (both must be clean).
