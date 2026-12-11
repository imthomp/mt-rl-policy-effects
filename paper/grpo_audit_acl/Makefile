PYTHON ?= $(if $(wildcard ../../.venv/bin/python),$(abspath ../../.venv/bin/python),python)
LATEXMK ?= latexmk
TECTONIC ?= tectonic
.PHONY: all stats scan tectonic clean class

all: stats scan
	$(LATEXMK) -pdf -interaction=nonstopmode -halt-on-error main.tex
	$(LATEXMK) -pdf -interaction=nonstopmode -halt-on-error supplement_tables.tex

stats:
	cd ../.. && $(PYTHON) src/analyze_study_summary.py
	cd ../.. && $(PYTHON) src/build_grpo_audit_paper.py
	cd ../.. && $(PYTHON) src/build_design_table.py
	cd ../.. && $(PYTHON) src/build_examples_table.py
	cd ../.. && $(PYTHON) src/plot_paper_figures.py

scan:
	cd ../.. && $(PYTHON) scripts/check_tex_numbers.py paper/grpo_audit_acl/main.tex paper/grpo_audit_acl/supplement_tables.tex

tectonic: stats scan
	$(TECTONIC) main.tex --keep-logs --keep-intermediates

clean:
	$(LATEXMK) -C main.tex

# CS 401R copy: named author, no line numbers; main.tex stays anonymous.
class: stats scan
	cd ../.. && $(PYTHON) scripts/build_class_copy.py
	$(LATEXMK) -pdf -interaction=nonstopmode -halt-on-error main_class.tex
