LATEXMK ?= latexmk
.PHONY: all notes scan
all:
	cp ../class_report/fig_bandit.pdf ../class_report/fig_story.pdf ../class_report/fig_gujarati.pdf ../../results/figures/overtranslation_blindspot.pdf .
	$(LATEXMK) -pdf -interaction=nonstopmode -halt-on-error main.tex
notes: all
	$(LATEXMK) -pdf -interaction=nonstopmode -halt-on-error -jobname=speaker_notes -usepretex='\def\NotesOnly{}' main.tex
	cd ../.. && python3 scripts/export_speaker_notes.py
scan:
	cd ../.. && python3 scripts/check_tex_numbers.py paper/class_slides/main.tex
