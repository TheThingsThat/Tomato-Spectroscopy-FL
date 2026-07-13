"""Load the vendored SDAAP label corpus and expose it for TF-IDF retrieval.

The SDAAP dataset (arXiv 2408.11557) labels each of 4461 papers by a 9-field
taxonomy: object of study, physical/chemical properties, research category
(qualitative/quantitative), mission, research method, spectral technique
(UV/VIS/NIR/Raman/LIBS/...), sample state, research domain (food/medicine/...),
and sub-domain. `scripts/fetch_sdaap.py` converts their `Labeled_paper.xlsx` into
a CSV under `data/`; this module reads it and builds one retrieval document per
paper by concatenating its label text — exactly what their TF-IDF step indexes.

Column-name agnostic on purpose: the vendored CSV headers may be English or the
originals, so we keep the FULL row text (`raw`) as the retrieval document and only
best-effort-map a few named fields for display. LLM-free.
"""

from __future__ import annotations

import csv
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

_HERE = os.path.dirname(__file__)
DEFAULT_CORPUS = os.path.join(_HERE, "data", "sdaap_labels.csv")

# case-insensitive substring patterns -> our canonical display field (best-effort only)
_FIELD_PATTERNS = {
    "object": ["object", "研究对象", "study"],
    "properties": ["propert", "性质"],
    "technique": ["spectral", "spectroscop", "technique", "光谱"],
    "domain": ["domain", "field", "领域"],
    "mission": ["mission", "task", "category"],
    "ml_method": ["chemometric", "machine", "model", "algorithm"],
}


@dataclass
class PaperLabel:
    """One SDAAP paper's labels. `raw` is the retrieval document (all cells joined);
    `fields` is a best-effort canonical mapping for display/debug only."""
    paper_id: str
    fields: Dict[str, str] = field(default_factory=dict)
    raw: str = ""
    source: str = ""

    def doc(self, use_fields: Optional[Sequence[str]] = None) -> str:
        """Retrieval document: joined named fields when requested (and present),
        else the full row text."""
        if not use_fields:
            return self.raw
        parts = [self.fields.get(f, "") for f in use_fields]
        joined = " ".join(p for p in parts if p).strip()
        return joined or self.raw


def _map_columns(headers: Sequence[str]) -> Dict[str, str]:
    """header -> canonical field (first pattern hit wins); unmatched headers ignored."""
    out: Dict[str, str] = {}
    for h in headers:
        hl = (h or "").strip().lower()
        for canon, pats in _FIELD_PATTERNS.items():
            if canon in out.values():
                continue
            if any(p in hl for p in pats):
                out[h] = canon
                break
    return out


def load_corpus(path: str = DEFAULT_CORPUS) -> List[PaperLabel]:
    """Read the vendored CSV into PaperLabel rows. Raises FileNotFoundError with a
    pointer to the fetch script if the corpus has not been vendored yet."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"SDAAP corpus not found at {path!r}. Run `python scripts/fetch_sdaap.py` "
            "to vendor it from the SDAAP GitHub repo first.")
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        headers = reader.fieldnames or []
        colmap = _map_columns(headers)
        # a paper-id column if one exists, else the row number
        id_col = next((h for h in headers if (h or "").strip().lower()
                       in ("paper_id", "id", "index", "doi", "title")), None)
        papers: List[PaperLabel] = []
        for i, row in enumerate(reader):
            cells = []
            for key, v in row.items():
                if key is None and isinstance(v, list):     # DictReader overflow on a ragged row
                    cells.extend(str(x).strip() for x in v if x not in (None, ""))
                elif v not in (None, ""):
                    cells.append(str(v).strip())
            raw = " ".join(c for c in cells if c and c.lower() != "nan")
            fields: Dict[str, str] = {}
            for h, canon in colmap.items():
                v = str(row.get(h, "") or "").strip()
                if v and v.lower() != "nan":
                    fields[canon] = v
            pid = str(row.get(id_col, "") or "").strip() if id_col else ""
            papers.append(PaperLabel(paper_id=pid or f"paper_{i}", fields=fields,
                                     raw=raw, source=pid or f"paper_{i}"))
    return papers


def build_retrieval_docs(papers: Sequence[PaperLabel],
                         use_fields: Optional[Sequence[str]] = None) -> List[str]:
    """One TF-IDF document per paper (full label text by default)."""
    return [p.doc(use_fields) for p in papers]
