"""Tests for the SDAAP central-server bootstrap (deterministic, no network)."""
import json
import os

import numpy as np

from tomato_fl import features as fm
from tomato_fl.insight_prompt import build_insight_prompt
from tomato_fl.sdaap import bootstrap as bs
from tomato_fl.sdaap import corpus as cp
from tomato_fl.sdaap import index_bridge as ib
from tomato_fl.sdaap import rag
from tomato_fl.sdaap.retrieval import TfidfRetriever


# --------------------------------------------------------------------------- retrieval
def test_tfidf_ranks_planted_paper():
    docs = [
        "tomato leaf disease visible near-infrared reflectance hyperspectral classification",
        "steel alloy laser-induced breakdown spectroscopy quantitative",
        "milk fat content Raman spectroscopy regression",
    ]
    r = TfidfRetriever(docs, min_df=1)
    hits = r.retrieve("tomato leaf visible near-infrared reflectance", k=3)
    assert hits[0].index == 0 and hits[0].score > 0


def test_corpus_load_and_docs(tmp_path):
    p = tmp_path / "labels.csv"
    p.write_text("object,technique,domain\n"
                 "tomato leaf,visible near-infrared,food\n"
                 "steel,LIBS,metallurgy\n", encoding="utf-8")
    papers = cp.load_corpus(str(p))
    assert len(papers) == 2
    docs = cp.build_retrieval_docs(papers)
    assert "tomato" in docs[0] and "visible" in docs[0]


# --------------------------------------------------------------------------- index bridge
def test_index_bridge_existing_new_and_oor():
    wl = np.linspace(380.0, 1021.0, 300)
    raw = [
        {"name": "NDVI"},                                                    # existing
        {"name": "RE_ratio_750_705", "formula": "R750/R705",                 # new, in-range
         "wavelengths_nm": [750, 705]},
        {"name": "NDWI", "formula": "(R860-R1240)/(R860+R1240)",             # OOR -> dropped
         "wavelengths_nm": [860, 1240]},
    ]
    specs, dropped = ib.finalize_candidates(raw, wl)
    names = {s.name: s for s in specs}
    assert names["NDVI"].kind == "existing" and names["NDVI"].feature == "NDVI"
    assert names["RE_ratio_750_705"].kind == "new" and names["RE_ratio_750_705"].template == "ratio"
    assert any(d.get("name") == "NDWI" for d in dropped)
    assert "NDWI" not in names


def test_compute_new_columns_matches_hand_calc():
    wl = np.array([680.0, 800.0])
    X = np.array([[1.0, 2.0], [3.0, 4.0]])          # R680, R800 per sample
    spec = ib.IndexSpec("SR_800_680", "new", template="ratio", wavelengths=(800.0, 680.0))
    M, nn, meanings = ib.compute_new_columns([spec], X, wl)
    assert nn == ["SR_800_680"] and M.shape == (2, 1)
    assert np.allclose(M[:, 0], [2.0, 4.0 / 3.0])


def test_norm_diff_template():
    wl = np.array([680.0, 800.0])
    X = np.array([[1.0, 2.0]])
    spec = ib.IndexSpec("nd", "new", template="norm_diff", wavelengths=(800.0, 680.0))
    M, _n, _m = ib.compute_new_columns([spec], X, wl)
    assert np.allclose(M[:, 0], [(2.0 - 1.0) / (2.0 + 1.0)])


# --------------------------------------------------------------------------- transfer gate
def _synthetic_trays():
    """3 trays over features [PRI, CTR2]. CTR2 inverts on tray C; PRI is consistent
    (diseased-low everywhere). Gate must keep PRI, drop CTR2."""
    rng = np.random.default_rng(0)
    names = ["PRI", "CTR2"]
    F_rows, y_rows, groups = [], [], []
    for tray, ctr2_high_is_diseased in (("A", True), ("B", True), ("C", False)):
        for _ in range(30):
            for cls in (0, 1):
                pri = rng.normal(-0.02 if cls == 1 else 0.02, 0.005)     # diseased-LOW always
                if ctr2_high_is_diseased:
                    ctr2 = rng.normal(0.9 if cls == 1 else 0.5, 0.05)    # diseased-HIGH
                else:
                    ctr2 = rng.normal(0.5 if cls == 1 else 0.9, 0.05)    # INVERTED: diseased-LOW
                F_rows.append([pri, ctr2]); y_rows.append(cls); groups.append(tray)
    return (np.array(F_rows), np.array(y_rows), np.array(groups), names)


def test_gate_rejects_inverter_keeps_consistent():
    F, y, groups, names = _synthetic_trays()
    train_idx = {t: np.where(groups == t)[0] for t in ("A", "B", "C")}
    meanings = {"PRI": "photochemical", "CTR2": "carter stress"}
    survivors, we, thr, report = bs.gate_and_template(names, F, y, names, train_idx, meanings)
    assert "PRI" in survivors and "CTR2" not in survivors
    assert we is not None and "PRI" in we
    assert thr["PRI"]["diseased_is_high"] is False


def test_gate_on_real_tomato_data():
    """Canonical check on the real 4-tray data: CTR2/NDRE invert on Tray1 -> dropped;
    PRI + nir_ratio_930_860 survive. Skips if the read-only data dir is unavailable."""
    try:
        from tomato_fl.domain import TomatoSpectraDomain
        from tomato_fl.evaluation import _core_matrix
        dom = TomatoSpectraDomain()
    except Exception:
        import pytest
        pytest.skip("tomato dataset not available")
    F, names, subset, Fc, y, groups, ci = _core_matrix(dom)
    train_idx = {t: np.where(groups == t)[0] for t in sorted(set(groups.tolist()))}
    meanings = {f.name: f.meaning for f in fm.FEATURE_SPECS}
    survivors, we, thr, report = bs.gate_and_template(list(fm.CORE_FEATURES), F, y, names,
                                                      train_idx, meanings)
    assert "PRI" in survivors
    assert "CTR2" not in survivors and "NDRE" not in survivors


# --------------------------------------------------------------------------- worked example
def test_build_worked_example_both_directions():
    lo = bs.build_worked_example("PRI", "(R531-R570)/(R531+R570)", -0.005, False, -0.012)
    assert "PRI <= -0.005 -> diseased" in lo and "< -0.005" in lo
    hi = bs.build_worked_example("CTR2", "R695/R760", 0.7, True, 0.82)
    assert "CTR2 > 0.7 -> diseased" in hi and "0.82 > 0.7" in hi


# --------------------------------------------------------------------------- prompt wiring
def test_build_insight_prompt_worked_example_override():
    feats = {f: 0.5 for f in fm.CORE_FEATURES}
    marker = "WORKED CALCULATION EXAMPLE for MYIDX (illustrative)"
    p = build_insight_prompt(feats, fm.CORE_FEATURES, show_work=True,
                             worked_example=marker, extra_meanings={"MYIDX": "R800/R680"})
    assert marker in p
    assert "a different, made-up leaf" not in p          # static PRI example was replaced


def test_build_insight_prompt_default_byte_stable():
    feats = {f: 0.5 for f in fm.CORE_FEATURES}
    a = build_insight_prompt(feats, fm.CORE_FEATURES, show_work=True)
    b = build_insight_prompt(feats, fm.CORE_FEATURES, show_work=True,
                             worked_example=None, extra_meanings=None)
    assert a == b and "a different, made-up leaf" in a


def test_extra_meaning_renders_for_new_index():
    feats = {"NEWIDX": 0.5}
    p = build_insight_prompt(feats, ["NEWIDX"], show_work=True,
                             extra_meanings={"NEWIDX": "R750/R705: red-edge ratio"})
    assert "NEWIDX = R750/R705: red-edge ratio" in p


# --------------------------------------------------------------------------- RAG (mock + parse)
class _FakeLLM:
    def __init__(self, reply):
        self.reply = reply
        self.n_calls = 0

    def complete(self, prompt):
        self.n_calls += 1
        return self.reply


def test_extract_entities_parses_json():
    llm = _FakeLLM('{"research_object":"tomato leaf","spectral_technique":"NIR",'
                   '"question_type":"method_selection"}')
    ent = rag.extract_entities("detect tomato disease", llm)
    assert ent.research_object == "tomato leaf" and ent.question_type == rag.CAT_METHOD


def test_synthesize_parses_json_with_preamble():
    reply = ('Reasoning: the papers suggest red-edge indices.\n'
             '{"techniques":["red-edge"],"indices":[{"name":"NDRE","wavelengths_nm":[800,710]}]}')
    llm = _FakeLLM(reply)
    out = rag.synthesize("need", rag.Entities("tomato", "nir"), [], llm)
    assert out["indices"][0]["name"] == "NDRE" and "red-edge" in out["techniques"]


def test_rag_result_json_roundtrip(tmp_path):
    r = rag.RagResult(need="n", entities={"research_object": "tomato"}, retrieved=[],
                      techniques=["nir"], raw_indices=[{"name": "PRI"}], provenance={"mock": True})
    p = tmp_path / "rag.json"
    bs.save_rag(r, str(p))
    back = bs.load_rag(str(p))
    assert back.need == "n" and back.raw_indices == [{"name": "PRI"}]
    assert back.techniques == ["nir"]


def test_mock_synthesis_exercises_all_bridge_paths():
    wl = np.linspace(380.0, 1021.0, 300)
    synth = rag._mock_synthesis(rag.Entities("tomato leaf", "vis nir"))
    specs, dropped = ib.finalize_candidates(synth["indices"], wl, synth["techniques"])
    kinds = {s.kind for s in specs}
    assert "existing" in kinds and "new" in kinds        # PRI/NDRE + RE_ratio_750_705
    assert any("NDWI" in d.get("name", "") for d in dropped)   # SWIR dropped


# --------------------------------------------------------------------------- review regressions
def test_oor_guard_is_strict():
    wl = np.linspace(380.0, 1021.0, 300)
    specs, dropped = ib.finalize_candidates(
        [{"name": "x", "formula": "R1022/R800", "wavelengths_nm": [1022, 800]}], wl)
    assert not specs and any(d["name"] for d in dropped)          # 1022 nm dropped, not snapped
    keep, _d = ib.finalize_candidates(
        [{"name": "y", "formula": "R1020/R800", "wavelengths_nm": [1020, 800]}], wl)
    assert keep and keep[0].kind == "new"                          # 1020 nm kept


def test_compound_formula_rejected_not_miscomputed():
    wl = np.linspace(380.0, 1021.0, 300)
    # TCARI-style with a coefficient, and an ambiguous ratio-of-difference -> both rejected
    specs, dropped = ib.finalize_candidates([
        {"name": "TCARI", "formula": "(R700-R670)-0.2*(R700-R550)*(R700/R670)",
         "wavelengths_nm": [700, 670, 550]},
        {"name": "amb", "formula": "(R800-R680)/R800", "wavelengths_nm": [800, 680]},
    ], wl)
    assert not any(s.kind == "new" for s in specs)                 # neither force-fit to a template


def test_alias_substring_no_false_positive():
    wl = np.linspace(380.0, 1021.0, 300)
    specs, dropped = ib.finalize_candidates([{"name": "spring index"}, {"name": "electric ratio"}], wl)
    feats = {s.feature for s in specs if s.kind == "existing"}
    assert "PRI" not in feats and "CTR2" not in feats              # 'pri'/'ctr' not matched mid-word


def test_new_index_never_shadows_base_feature():
    wl = np.linspace(380.0, 1021.0, 300)
    specs, _d = ib.finalize_candidates(
        [{"name": "nir_ratio_930_860", "formula": "R980/R840", "wavelengths_nm": [980, 840]}], wl)
    match = [s for s in specs if s.name == "nir_ratio_930_860"]
    assert match and match[0].kind == "existing"                   # routed to base, not a dup 'new'


def test_new_index_name_sanitized_to_token():
    wl = np.linspace(380.0, 1021.0, 300)
    specs, _d = ib.finalize_candidates(
        [{"name": "Green/Red Ratio (GRR)", "formula": "R573/R696", "wavelengths_nm": [573, 696]}], wl)
    new = [s for s in specs if s.kind == "new"]
    assert new and new[0].name == "GRR"                            # acronym extracted, \\w+ safe


def test_extract_json_skips_stray_brace_and_instring_brace():
    assert rag._extract_json('The set {NDVI, PRI} works. JSON: {"a": 1}') == {"a": 1}
    assert rag._extract_json('{"formula": "R800/R680 } weird", "x": 1}')["x"] == 1


def test_extract_entities_rejects_offschema():
    ent = rag.extract_entities("tomato nir disease",
                               _FakeLLM('{"research_object":["a","b"],"spectral_technique":{"x":1}}'))
    assert ent.research_object == "tomato leaf"                     # non-scalar -> mock fallback
    ent2 = rag.extract_entities("x", _FakeLLM('{"research_object":"tomato","question_type":5}'))
    assert ent2.question_type == rag.CAT_METHOD                     # invalid category -> default


def test_corpus_ragged_row_no_repr_noise(tmp_path):
    p = tmp_path / "ragged.csv"
    p.write_text("a,b\n1,2,3,4\n", encoding="utf-8")
    papers = cp.load_corpus(str(p))
    assert "[" not in papers[0].raw and "3" in papers[0].raw and "4" in papers[0].raw


def test_retriever_degenerate_corpus_no_crash():
    r = TfidfRetriever(["the and of", "a an the"])                  # only stop-words
    assert r.retrieve("the", k=2)                                   # constructs + queries, no crash


def test_derive_threshold_zero_gap_made_up_offset():
    names = ["f"]
    F = np.array([[0.5], [0.5], [0.9], [0.3], [0.5], [0.51]])
    y = np.array([1, 1, 1, 0, 0, 0])                               # equal class medians (gap 0)
    thr, dhi, made_up, gap = bs.derive_threshold("f", {"A": (F, y)}, names)
    assert made_up != thr                                          # strictly off the threshold
