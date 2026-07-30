# Makefile — one-command build. Regenerates tables/figures from experiment JSON, then compiles the PDF.
#
#   make          # figures + tables + macros, then compile main.pdf
#   make data     # only regenerate tables/, figures/, macros.tex from research_loop/experiments/**
#   make pdf      # only compile (assumes data already generated)
#   make clean    # remove build intermediates (keeps generated tables/figures)
#
# Requirements: a LaTeX engine (tectonic OR latexmk+bibtex) and the project venv Python for the generators.
# Override the interpreters if your paths differ:
PY     ?= ../.venv-nvflare/Scripts/python.exe
REPO   ?= ..
TECTONIC ?= tectonic

.PHONY: all data pdf clean
all: data pdf

data:
	cd $(REPO) && "$(PY)" paper/scripts/run_universal_5seed.py
	cd $(REPO) && "$(PY)" paper/scripts/make_tables.py
	cd $(REPO) && PYTHONPATH=. "$(PY)" paper/scripts/make_figs.py

pdf:
	$(TECTONIC) main.tex
	# Alternative engine: latexmk -pdf -bibtex main.tex

clean:
	rm -f main.aux main.bbl main.blg main.log main.out
