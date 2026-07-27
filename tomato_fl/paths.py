"""Single source of truth for where the read-only datasets live.

The project was written on a Windows machine where the two datasets sat in two
separate Desktop folders (`Tomato Data 2024`, `Milk Near Infared Data`) and every
consumer hardcoded an absolute `C:\\...` literal -- 13 of them. Moving machines
therefore meant a 13-site edit. This module is that edit's replacement: consumers
import from here, and a machine move is one env var (or one line below).

Every value is overridable by environment variable, so the same checkout works on
another machine without touching the source:

    TOMATO_DATA_ROOT   parent folder holding both datasets
    TOMATO_DATA_DIR    folder of `Tray*_day5_*.csv`   (defaults to the root)
    MILK_CSV           full path to the milk composition CSV

NOTE the macOS layout differs from the Windows one in two ways that matter:
  1. BOTH datasets live in the same folder, so `data_spectra.load_dataset` must
     glob `Tray*.csv` rather than `*.csv` or it will try to parse the milk CSV
     as a tray file.
  2. The milk CSV is named `Milk Composition Data Table.csv`, not `data_table.csv`.

The data folder is READ-ONLY by project rule (see CLAUDE.md): read the CSVs, never
write into it.
"""

from __future__ import annotations

import os

# -- the data (read-only) -----------------------------------------------------
DEFAULT_DATA_ROOT = "/Users/timtian/Desktop/Projects/Data"

DATA_ROOT = os.environ.get("TOMATO_DATA_ROOT", DEFAULT_DATA_ROOT)
TOMATO_DATA_DIR = os.environ.get("TOMATO_DATA_DIR", DATA_ROOT)
MILK_CSV = os.environ.get(
    "MILK_CSV", os.path.join(DATA_ROOT, "Milk Composition Data Table.csv")
)

# -- the repo (writable) ------------------------------------------------------
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EDA_DIR = os.path.join(REPO_ROOT, "00_eda")
