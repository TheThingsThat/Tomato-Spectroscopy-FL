# BUILD.md

## One command
```
make            # regenerate tables + figures + macros from experiment JSON, then compile main.pdf
```

## What gets built, and from what
```
research_loop/experiments/**/metrics.json          (the ONLY source of numbers)
        |                                   |
   scripts/make_tables.py             scripts/make_figs.py
        |                                   |
   macros.tex + tables/table_main.tex   figures/*.pdf
        \                                  /
                       main.tex  --(tectonic / latexmk)-->  main.pdf
```
- `scripts/run_universal_5seed.py` (re)generates `experiments/paper/universal_5seed.json` — the 5-seed
  universal-model numbers. Run once before `make_tables.py`; `make data` does this for you.
- No number is hardcoded in the `.tex`: prose reads macros from `macros.tex`, the results table is the
  generated fragment `tables/table_main.tex`.

## LaTeX engine
Any modern engine works. The paper was developed and compiled with **tectonic** (self-contained, fetches
`IEEEtran` and dependencies on demand):
```
tectonic main.tex          # -> main.pdf, runs bibtex passes automatically
```
On a machine with a full TeX Live / MiKTeX instead:
```
latexmk -pdf -bibtex main.tex
```

## Python environment
The generators use the project venv (`../.venv-nvflare`) with `numpy`, `scipy`, `scikit-learn`,
`matplotlib`, and the repo modules (`research_loop.*`, `tomato_fl.*`). Run generators from the **repo root**
with `PYTHONPATH=.` (the Makefile does this). `matplotlib` and `pypdf` were added to the venv during
development (`pip install matplotlib pypdf`).

## Notes
- This machine had **no system TeX** at development time; `tectonic` was used as a portable engine. The
  `Makefile`'s `TECTONIC ?= tectonic` variable lets you point at whatever binary you have.
- Figures are vector PDF, regenerated from data; `scripts/make_figs.py` also emits PNG previews if the
  `FIGPNG=<dir>` environment variable is set.
