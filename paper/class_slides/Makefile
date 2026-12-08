LATEXMK ?= latexmk
.PHONY: all scan
all:
	cp ../class_report/fig_bandit.pdf ../class_report/fig_story.pdf ../class_report/fig_gujarati.pdf ../../results/figures/overtranslation_blindspot.pdf .
	$(LATEXMK) -pdf -interaction=nonstopmode -halt-on-error main.tex
scan:
	cd ../.. && python3 scripts/check_tex_numbers.py paper/class_slides/main.tex
