# Makefile -- build the IEEE MIT URTC 2026 submission.
#
#   make            # compile main.pdf, then report the page count against the 5-page limit
#   make pdf        # compile main.pdf only
#   make data       # regenerate tables/ and figures/ from the repo artifacts (0-API)
#   make replicates # refit and rewrite artifacts/per_replicate_milk.json (0-API, ~2 min)
#   make verify     # refit and check artifacts/per_replicate_milk.json still reproduces
#   make pages      # report the page count of an existing main.pdf
#   make check      # report undefined references, missing citations and overfull boxes
#   make clean      # remove build intermediates, keep main.pdf and the generated assets
#
# ENGINE. The 2025 submission was built with tectonic (see old_paper/paper/BUILD.md), which
# is self-contained and fetches IEEEtran, newtx and their dependencies on demand. This
# machine carries no system TeX, so tectonic is the default. Point TECTONIC at your binary,
# or set ENGINE=latex to run the classic pdflatex + bibtex + pdflatex + pdflatex cycle.
#
#   make TECTONIC=/path/to/tectonic
#   make ENGINE=latex
#
# The 5-page limit counts references. `make` fails loudly when the PDF runs long.

PY       ?= ../.venv/bin/python
REPO     ?= ..
TECTONIC ?= tectonic
PDFLATEX ?= pdflatex
BIBTEX   ?= bibtex
ENGINE   ?= tectonic
MAXPAGES ?= 5

.PHONY: all pdf data replicates verify pages check clean engine

all: engine pdf pages

# Fail early and usefully. This machine had no system TeX when the paper was assembled;
# the draft was built with an upstream tectonic 0.17.0 binary. Point TECTONIC at yours,
# run `make ENGINE=latex` on a TeX Live box, or upload to Overleaf.
engine:
ifeq ($(ENGINE),latex)
	@command -v $(PDFLATEX) >/dev/null || { echo "no $(PDFLATEX) on PATH"; exit 1; }
	@command -v $(BIBTEX)   >/dev/null || { echo "no $(BIBTEX) on PATH"; exit 1; }
else
	@command -v $(TECTONIC) >/dev/null || [ -x "$(TECTONIC)" ] || { \
	  echo "no tectonic on PATH. Set TECTONIC=/path/to/tectonic, or use ENGINE=latex."; exit 1; }
endif

pdf:
ifeq ($(ENGINE),latex)
	$(PDFLATEX) -interaction=nonstopmode -halt-on-error main.tex
	$(BIBTEX) main
	$(PDFLATEX) -interaction=nonstopmode -halt-on-error main.tex
	$(PDFLATEX) -interaction=nonstopmode -halt-on-error main.tex
else
	# --keep-logs is load-bearing: `make pages` and `make check` read main.log.
	# Do NOT add `-r 0`. That caps the rerun count and can ship a PDF whose
	# citations never resolved. Tectonic's default loop runs bibtex and reruns.
	$(TECTONIC) --keep-logs --keep-intermediates main.tex
endif

data:
	cd $(REPO) && PYTHONPATH=. "$(PY)" new_paper/scripts/make_tables.py
	cd $(REPO) && PYTHONPATH=. "$(PY)" new_paper/scripts/make_fig1.py
	cd $(REPO) && PYTHONPATH=. "$(PY)" new_paper/scripts/make_per_replicate.py

# Refit every representation and compare against artifacts/per_replicate_milk.json. This is the
# only target that can fail on a number rather than on a build error, so it is separate from
# `data`. It costs about two minutes and calls no LLM.
replicates:
	cd $(REPO) && PYTHONPATH=. "$(PY)" new_paper/scripts/make_per_replicate.py --recompute

verify:
	cd $(REPO) && PYTHONPATH=. "$(PY)" new_paper/scripts/make_per_replicate.py --check

# Page count. main.log is the reliable source: tectonic writes the PDF with compressed
# object streams, so a /Count regex over main.pdf finds nothing. The PDF scan stays as a
# fallback for engines that write an uncompressed catalog.
pages:
	@"$(PY)" -c "import re,sys;\
log=open('main.log',encoding='utf8',errors='replace').read();\
m=re.findall(r'Output written on \S+ \((\d+) pages',log);\
n=int(m[-1]) if m else max([int(x) for x in re.findall(rb'/Count\s+(\d+)',open('main.pdf','rb').read())] or [-1]);\
print('main.pdf pages: %d  (limit %s)'%(n,'$(MAXPAGES)'));\
sys.exit(0 if 0 < n <= $(MAXPAGES) else 1)"

check:
	@echo "--- undefined references and missing citations ---"
	@grep -iE "undefined (reference|citation)|There were undefined" main.log || echo "none"
	@echo "--- overfull boxes over 10pt ---"
	@grep -E "Overfull \\\\[hv]box \(([0-9]{2,}|1[0-9]\.)" main.log || echo "none"

clean:
	rm -f main.aux main.bbl main.blg main.log main.out main.toc main.fls main.fdb_latexmk
