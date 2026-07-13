"""The SDAAP RAG pipeline with NaviGator black-box models in the LLM seats.

SDAAP's own LLM1 (entity extractor) and LLM2 (synthesizer) are fine-tuned LoRA
models whose weights are unreleased, and fine-tuning conflicts with our
inference-only design. So we reproduce their METHOD — LLM1 entity extraction ->
TF-IDF retrieval -> LLM2 synthesis — running the two LLM roles through
`BlackBoxLLM` (NaviGator), few-shot-grounded by their released question/label pairs.

Everything here has a deterministic mock path (mock=True or llm=None) so the whole
pipeline runs offline for tests and smoke.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

from tomato_fl.sdaap.corpus import PaperLabel
from tomato_fl.sdaap.retrieval import RetrievedPaper, TfidfRetriever

# question categories (SDAAP): method-selection == our use case (their "Category 1")
CAT_METHOD = "method_selection"
CAT_MODELING = "modeling"


@dataclass
class Entities:
    research_object: str = ""
    spectral_technique: str = ""
    question_type: str = CAT_METHOD

    def query(self) -> str:
        return " ".join(x for x in (self.research_object, self.spectral_technique) if x).strip()

    def as_dict(self) -> Dict[str, str]:
        return {"research_object": self.research_object,
                "spectral_technique": self.spectral_technique,
                "question_type": self.question_type}


def _extract_json(text: str) -> Optional[dict]:
    """Extract the first valid JSON OBJECT from an LLM reply, tolerant of reasoning
    preamble, code fences, stray EARLIER braces, and braces inside string values. Uses
    json.JSONDecoder().raw_decode (string- and nesting-aware). None if nothing parses."""
    if not text:
        return None
    # 1) fenced ```json ... ``` blocks
    for m in re.finditer(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL):
        try:
            obj = json.loads(m.group(1))
            if isinstance(obj, dict):
                return obj
        except (ValueError, TypeError):
            pass
    # 2) scan EVERY '{' and let raw_decode consume a full object from there (handles a
    #    stray earlier '{' and '}' characters inside string values, unlike a naive counter)
    dec = json.JSONDecoder()
    idx = text.find("{")
    while idx != -1:
        try:
            obj, _end = dec.raw_decode(text[idx:])
            if isinstance(obj, dict):
                return obj
        except ValueError:
            pass
        idx = text.find("{", idx + 1)
    return None


_ENTITY_INSTRUCTION = (
    "You extract structured entities from a spectral-analysis diagnosis question, in the "
    "style of the SDAAP knowledge base. Reply with ONLY a JSON object with keys "
    '"research_object" (what is being examined, e.g. "tomato leaf"), "spectral_technique" '
    '(e.g. "visible near-infrared reflectance", "Raman", "hyperspectral"), and '
    '"question_type" (one of "method_selection" = which detection method/indices to use, '
    'or "modeling" = post-acquisition analysis).')


def extract_entities(need: str, llm=None, mock: bool = False,
                     fewshot: Optional[Sequence[str]] = None) -> Entities:
    """LLM1: NL need -> (research_object, spectral_technique, question_type)."""
    if mock or llm is None:
        return _mock_entities(need)
    prompt = _ENTITY_INSTRUCTION
    if fewshot:
        prompt += "\n\nExamples:\n" + "\n".join(fewshot[:4])
    prompt += f'\n\nQuestion: "{need}"\nJSON:'
    obj = _extract_json(llm.complete(prompt)) or {}

    def _scalar(v, default=""):
        # accept only scalar values; a list/dict (off-schema LLM output) -> default
        return str(v).strip() if isinstance(v, (str, int, float)) and not isinstance(v, bool) else default

    ro = _scalar(obj.get("research_object"))
    st = _scalar(obj.get("spectral_technique"))
    qt = _scalar(obj.get("question_type"), CAT_METHOD) or CAT_METHOD
    if qt not in (CAT_METHOD, CAT_MODELING):
        qt = CAT_METHOD
    return Entities(ro, st, qt) if (ro or st) else _mock_entities(need)


def _mock_entities(need: str) -> Entities:
    low = (need or "").lower()
    obj = "tomato leaf" if "tomato" in low else ("plant leaf" if "leaf" in low or "plant" in low else "sample")
    if "raman" in low:
        tech = "Raman spectroscopy"
    elif "nir" in low or "near-infrared" in low or "near infrared" in low or "vis" in low or "reflectance" in low:
        tech = "visible near-infrared reflectance"
    else:
        tech = "spectroscopy"
    qtype = CAT_MODELING if ("model" in low or "preprocess" in low or "regression" in low) else CAT_METHOD
    return Entities(obj, tech, qtype)


_SYNTH_INSTRUCTION = (
    "You are a spectroscopy methods advisor. Using ONLY the retrieved literature labels "
    "below, recommend the spectral DETECTION METHODS and concrete spectral INDICES for the "
    "user's need. Prefer indices with explicit wavelengths (nm) when the literature supports "
    "them. Reply with ONLY a JSON object:\n"
    '{"techniques": ["..."], "indices": [{"name": "...", "formula": "R800/R680 or '
    '(R800-R680)/(R800+R680)", "wavelengths_nm": [800,680], "rationale": "...", "source": "..."}]}\n'
    "Rules: name real vegetation/stress indices (NDVI, NDRE, PRI, CTR2, red-edge, water band, "
    "etc.) where relevant; give wavelengths in nanometers; keep it to the most relevant 4-8 indices.")


def synthesize(need: str, entities: Entities, papers: Sequence[RetrievedPaper],
               llm=None, mock: bool = False) -> dict:
    """LLM2: retrieved labels + need -> {"techniques":[...], "indices":[{...}]}."""
    if mock or llm is None:
        return {**_mock_synthesis(entities), "_fallback": "mock"}
    context = "\n".join(f"- {p.doc}" for p in papers[:10])
    prompt = (f"{_SYNTH_INSTRUCTION}\n\nUser need: \"{need}\"\n"
              f"Entities: {entities.as_dict()}\n\nRetrieved literature labels:\n{context}\n\nJSON:")
    raw = llm.complete(prompt)
    obj = _extract_json(raw)
    if not obj or "indices" not in obj:
        # LLM returned nothing parseable (e.g. gpt-oss empty content at low max_tokens):
        # fall back to a safe recommendation but SIGNAL it so it is never mistaken for real.
        return {**_mock_synthesis(entities), "_fallback": "empty" if not (raw or "").strip() else "unparsed"}
    obj.setdefault("techniques", [])
    obj["indices"] = [i for i in obj.get("indices", []) if isinstance(i, dict)]
    return obj


def _mock_synthesis(entities: Entities) -> dict:
    """A realistic fixed recommendation exercising all three bridge paths:
    an existing feature (PRI/NDRE), a NEW in-range index (red-edge ratio), and an
    OUT-OF-RANGE index (SWIR water) that the bridge must drop."""
    return {
        "techniques": ["visible near-infrared reflectance", "red-edge analysis"],
        "indices": [
            {"name": "PRI", "formula": "(R531-R570)/(R531+R570)", "wavelengths_nm": [531, 570],
             "rationale": "photochemical/xanthophyll stress", "source": "mock"},
            {"name": "NDRE", "formula": "(R800-R710)/(R800+R710)", "wavelengths_nm": [800, 710],
             "rationale": "red-edge chlorophyll", "source": "mock"},
            {"name": "RE_ratio_750_705", "formula": "R750/R705", "wavelengths_nm": [750, 705],
             "rationale": "red-edge reflectance ratio (new index, in range)", "source": "mock"},
            {"name": "NDWI_860_1240", "formula": "(R860-R1240)/(R860+R1240)",
             "wavelengths_nm": [860, 1240], "rationale": "water index (SWIR, out of range)", "source": "mock"},
        ],
    }


@dataclass
class RagResult:
    """The one-time RAG output: entities + retrieved papers + raw index recommendations.
    The transfer gate + CoT templating are applied downstream (bootstrap.gate_and_template)."""
    need: str
    entities: Dict[str, str]
    retrieved: List[dict]                       # [{index, score, doc}]
    techniques: List[str]
    raw_indices: List[dict]                     # LLM2 recommendation dicts (pre-bridge)
    provenance: Dict[str, object] = field(default_factory=dict)


def sdaap_query(need: str, papers: Sequence[PaperLabel], retriever: TfidfRetriever,
                llm1=None, llm2=None, mock: bool = False,
                fewshot: Optional[Sequence[str]] = None) -> RagResult:
    """End-to-end: extract entities -> retrieve -> synthesize -> RagResult."""
    ent = extract_entities(need, llm1, mock=mock, fewshot=fewshot)
    k = 10 if ent.question_type == CAT_METHOD else 5
    hits = retriever.retrieve(ent.query() or need, k=k)
    synth = synthesize(need, ent, hits, llm2, mock=mock)
    fallback = synth.pop("_fallback", None)
    retrieved = [{"index": h.index, "score": round(h.score, 4),
                  "source": papers[h.index].source if h.index < len(papers) else "",
                  "doc": h.doc[:300]} for h in hits]
    return RagResult(
        need=need, entities=ent.as_dict(), retrieved=retrieved,
        techniques=list(synth.get("techniques", [])),
        raw_indices=list(synth.get("indices", [])),
        provenance={"n_papers": len(papers), "top_k": k, "mock": bool(mock or llm2 is None),
                    "synthesis_fallback": fallback},
    )
