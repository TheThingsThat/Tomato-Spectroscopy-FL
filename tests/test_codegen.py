"""Tests for contract-verified codegen (tomato_fl/agent/codegen.py). Zero API calls.

`chat` is injected, so the whole generate -> judge -> repair loop is exercised with scripted
model replies. The four headline tests each pin one predecessor defect; the last section is
the pre-registered FALSIFIER, which the suite FAILS on purpose — that negative is what scopes
the claim from "oracle" down to "safety net with a narrow correctness core".
"""
import json
import os
import re

import numpy as np
import pytest

from tomato_fl.agent import codegen
from tomato_fl.agent.contracts import ProbeData, default_suite

WL = np.linspace(400.0, 1000.0, 40)
CLONE_CACHE = r"C:\Users\ziyou.tian\Desktop\LUMIR-repro\generated_dsp"


def _probe(kind="feature", n=24):
    rng = np.random.default_rng(0)
    X = rng.uniform(0.1, 0.9, (n, WL.size))
    return ProbeData.from_arrays(X, WL, np.array([0, 1] * (n // 2)), kind=kind, m=12)


GOOD = ("```python\nimport numpy as np\n"
        "def compute(X, wavelengths):\n"
        "    X = np.asarray(X, float)\n"
        "    return (X[:, 10] / (X[:, 20] + 1e-9))[:, None], ['ratio']\n```")
ROW_DEPENDENT = ("```python\nimport numpy as np\n"
                 "def compute(X, wavelengths):\n"
                 "    X = np.asarray(X, float)\n"
                 "    return (X - X.mean(axis=0))[:, :2], ['a', 'b']\n```")


def _scripted(*replies):
    """A chat() that returns the given replies in order, recording every prompt it saw."""
    seen = []

    def chat(prompt):
        seen.append(prompt)
        return replies[min(len(seen) - 1, len(replies) - 1)]

    chat.prompts = seen
    return chat


# ====================================================== DEFECT 1: the cache key
def test_cache_key_covers_everything_that_changes_the_output():
    """The predecessor hashed `method|kind|contract_version`. So editing `description`,
    swapping the model, or retrieving different papers all returned the OLD cached function —
    you could rewrite the prompt, see no change, and conclude the prompt did not matter."""
    base = dict(method="MTVI1", kind="feature", description="d", model="m", papers_text="p")
    k = codegen.cache_key(**base)
    assert k != codegen.cache_key(**{**base, "description": "d2"}), "description must bust the cache"
    assert k != codegen.cache_key(**{**base, "model": "m2"}), "model must bust the cache"
    assert k != codegen.cache_key(**{**base, "papers_text": "p2"}), "papers must bust the cache"
    assert k == codegen.cache_key(**base), "and it must still be deterministic"


def test_tightening_a_contract_invalidates_code_that_only_passed_the_loose_one():
    """The subtle half. Without the suite digest in the key, a function certified under a
    loose tolerance keeps its `registered` badge forever after the gate is tightened."""
    a = codegen.cache_key("m", "feature", "d", "mod", "p", rtol=1e-8)
    b = codegen.cache_key("m", "feature", "d", "mod", "p", rtol=1e-12)
    assert a != b
    assert codegen.suite_digest("feature") != codegen.suite_digest("supervised_feature")


# ====================================================== DEFECT 2: kind dispatch
def test_unknown_kind_raises_instead_of_defaulting_to_feature():
    """The predecessor kept `ENTRY`, `N_ARGS`, the prompt if/elif, the probe branch and the
    registration dispatch in five places, and the dispatch's `else` silently registered
    anything unrecognised AS A PLAIN FEATURE. One table; a miss raises."""
    with pytest.raises(codegen.UnknownKind, match="predictor"):
        codegen.kind_spec("predictor")
    with pytest.raises(codegen.UnknownKind):
        codegen.as_bank_entry({"kind": "nonsense", "passed": True, "source": "x",
                               "entrypoint": "compute"}, WL)


def test_the_kind_table_is_internally_consistent():
    """The property the five-table layout could not guarantee: every kind agrees with itself."""
    for name, ks in codegen.KINDS.items():
        assert ks.kind == name
        assert ks.n_args == (3 if name == "supervised_feature" else 2)
        assert ks.signature.startswith(f"def {ks.entrypoint}(")
        assert ks.signature.count(",") == ks.n_args - 1
        assert default_suite(name).gates, f"{name} must have gates"


def test_generate_refuses_an_unknown_kind_before_spending_a_token():
    chat = _scripted(GOOD)
    with pytest.raises(codegen.UnknownKind):
        codegen.generate_with_repair(chat, "m", "", "", "predictor", _probe())
    assert chat.prompts == [], "it must raise BEFORE calling the model"


# ====================================================== DEFECT 3: the repair loop
def test_repair_shows_the_model_its_own_code_and_the_numbers():
    """The predecessor sent `YOUR PREVIOUS ATTEMPT FAILED at stage [degenerate: ]` — a stage
    word and an empty string, to a model that never saw the code it wrote."""
    chat = _scripted(ROW_DEPENDENT, GOOD)
    res = codegen.generate_with_repair(chat, "m", "", "", "feature", _probe(), max_rounds=3)
    assert res["passed"] and res["rounds"] == 2

    repair = chat.prompts[1]
    assert "X.mean(axis=0)" in repair                    # (1) its own previous source
    assert "RowIndependent" in repair                    # (2) the contract by name
    assert re.search(r"expected f\(X\)\[\d+\] == f\(X\[\[\d+\]\]\)\[0\]", repair)   # (3) expected
    assert re.search(r"observed max\|d\|=[\d.e+-]+", repair)                        # (4) observed
    assert "max_abs_dev" in repair                       # (5) the evidence dict rides along
    assert "PREVIOUS ATTEMPT" in chat.prompts[1] and "PREVIOUS ATTEMPT" not in chat.prompts[0]


def test_failure_after_max_rounds_is_reported_not_raised():
    chat = _scripted(ROW_DEPENDENT)
    res = codegen.generate_with_repair(chat, "m", "", "", "feature", _probe(), max_rounds=2)
    assert not res["passed"] and res["source"] is None and res["rounds"] == 2
    assert len(res["history"]) == 2
    assert all(h["contract"].startswith("RowIndependent") for h in res["history"])


def test_an_llm_exception_is_a_round_not_a_crash():
    def chat(prompt):
        raise TimeoutError("upstream 504")

    res = codegen.generate_with_repair(chat, "m", "", "", "feature", _probe(), max_rounds=2)
    assert not res["passed"] and res["history"][0]["contract"] == "LLMError"


def test_prose_around_the_code_block_is_tolerated():
    chat = _scripted("Sure! Here you go:\n\n" + GOOD + "\n\nHope that helps.")
    assert codegen.generate_with_repair(chat, "m", "", "", "feature", _probe())["passed"]


def test_the_first_code_block_that_defines_a_function_wins():
    """Models routinely emit a usage snippet first."""
    chat = _scripted("```python\nX = load()   # example usage\n```\n" + GOOD)
    assert codegen.generate_with_repair(chat, "m", "", "", "feature", _probe())["passed"]


# ====================================================== the prompt
def test_the_prompt_states_the_contract_the_code_is_judged_by():
    p = codegen.build_prompt("MTVI1", "a vegetation index", "some paper text", "feature")
    assert "ROW-INDEPENDENT" in p and "f(X)[i]" in p
    assert "DETERMINISTIC" in p and "FINITE" in p
    assert "def compute(X, wavelengths):" in p
    assert "REFERENCE DATA" in p, "paper text is observed content, and the prompt must say so"


def test_the_supervised_prompt_warns_about_the_leak_it_will_be_tested_for():
    p = codegen.build_prompt("Fisher selection", "", "", "supervised_feature")
    assert "def compute(X, y, wavelengths):" in p
    assert "LEAK" in p and "SELECT" in p


# ====================================================== cache behaviour
def test_cache_hit_costs_zero_llm_calls(tmp_path):
    chat = _scripted(GOOD)
    kw = dict(description="d", model="m", cache_dir=str(tmp_path))
    r1 = codegen.load_or_generate(chat, "ratio", "feature", _probe(), **kw)
    assert r1["passed"] and not r1["cached"] and len(chat.prompts) == 1

    r2 = codegen.load_or_generate(chat, "ratio", "feature", _probe(), **kw)
    assert r2["cached"] and len(chat.prompts) == 1, "a cache hit must not call the model"
    assert r2["source"] == r1["source"]


def test_editing_the_description_regenerates(tmp_path):
    chat = _scripted(GOOD)
    codegen.load_or_generate(chat, "ratio", "feature", _probe(), description="v1",
                            model="m", cache_dir=str(tmp_path))
    codegen.load_or_generate(chat, "ratio", "feature", _probe(), description="v2",
                            model="m", cache_dir=str(tmp_path))
    assert len(chat.prompts) == 2, "the predecessor silently reused v1's function for v2"


def test_a_tampered_cache_is_re_judged_not_trusted(tmp_path):
    chat = _scripted(GOOD)
    kw = dict(description="d", model="m", cache_dir=str(tmp_path))
    rec = codegen.load_or_generate(chat, "ratio", "feature", _probe(), **kw)

    path = os.path.join(str(tmp_path), f"{rec['key']}.json")
    with open(path, encoding="utf-8") as f:
        bad = json.load(f)
    bad["source"] = ("import numpy as np\ndef compute(X, wavelengths):\n"
                     "    X = np.asarray(X, float)\n"
                     "    return (X - X.mean(axis=0))[:, :2], ['a', 'b']\n")   # now row-dependent
    with open(path, "w", encoding="utf-8") as f:
        json.dump(bad, f)

    r = codegen.load_or_generate(chat, "ratio", "feature", _probe(), **kw)
    assert len(chat.prompts) == 2, "the hand-edited source must be re-evaluated and regenerated"
    assert r["passed"] and not r["cached"]


def test_a_known_bad_method_does_not_re_burn_rounds(tmp_path):
    chat = _scripted(ROW_DEPENDENT)
    kw = dict(description="d", model="m", cache_dir=str(tmp_path), max_rounds=2)
    r1 = codegen.load_or_generate(chat, "hopeless", "feature", _probe(), **kw)
    assert not r1["passed"] and len(chat.prompts) == 2
    r2 = codegen.load_or_generate(chat, "hopeless", "feature", _probe(), **kw)
    assert r2["cached"] and len(chat.prompts) == 2


def test_registration_refuses_a_function_that_failed_its_contracts():
    with pytest.raises(ValueError, match="did not pass"):
        codegen.as_bank_entry({"method": "m", "kind": "feature", "passed": False,
                               "source": None, "entrypoint": "compute"}, WL)


# ====================================================== preprocess is row-independent BY CHOICE
def test_a_batch_fitting_preprocess_is_rejected():
    """MSC/EMSC/batch-SNV are the canonical NIR preprocessors and they all fit on the dataset.
    Under this codebase's definition they are models, not preprocesses. Leaving `preprocess`
    ungated would reintroduce, through the side door, exactly the leak `_core_matrix` assumes
    away — so the kind is deliberately narrower than the literature's usage."""
    msc = ("```python\nimport numpy as np\n"
           "def preprocess(X, wavelengths):\n"
           "    X = np.asarray(X, float)\n"
           "    ref = X.mean(axis=0)                      # fits on the BATCH: this is the leak\n"
           "    out = np.empty_like(X)\n"
           "    for i in range(X.shape[0]):\n"
           "        b, a = np.polyfit(ref, X[i], 1)\n"
           "        out[i] = (X[i] - a) / (b + 1e-9)\n"
           "    return out\n```")
    chat = _scripted(msc)
    res = codegen.generate_with_repair(chat, "MSC", "", "", "preprocess", _probe("preprocess"),
                                       max_rounds=1)
    assert not res["passed"]
    assert res["history"][0]["contract"].startswith("RowIndependent")


def test_a_row_wise_preprocess_passes():
    snv = ("```python\nimport numpy as np\n"
           "def preprocess(X, wavelengths):\n"
           "    X = np.asarray(X, float)\n"
           "    m = X.mean(axis=1, keepdims=True)         # per ROW: legitimate\n"
           "    s = X.std(axis=1, keepdims=True) + 1e-9\n"
           "    return (X - m) / s\n```")
    assert codegen.generate_with_repair(_scripted(snv), "SNV", "", "", "preprocess",
                                        _probe("preprocess"), max_rounds=1)["passed"]


def test_a_preprocess_that_reduces_the_band_axis_is_rejected():
    """Otherwise `preprocess` is just `feature` under another name, and the output silently
    desynchronises from `wavelengths`, which every band lookup indexes by."""
    shrink = ("```python\nimport numpy as np\n"
              "def preprocess(X, wavelengths):\n"
              "    X = np.asarray(X, float)\n"
              "    return X[:, :3]\n```")
    res = codegen.generate_with_repair(_scripted(shrink), "shrink", "", "", "preprocess",
                                       _probe("preprocess"), max_rounds=1)
    assert not res["passed"] and res["history"][0]["contract"] == "SameShapeAsInput"


# ====================================================== replay of the predecessor's cache
@pytest.mark.skipif(not os.path.isdir(CLONE_CACHE), reason="the predecessor's cache is not on this machine")
def test_fisher_band_selection_was_registered_and_is_now_rejected():
    """The retroactive audit, pinned. This function passed the predecessor's AST gate, its probe
    (finite / non-constant / deterministic) AND the AUC-sign transfer gate -> `registered`. It
    picks its bands using every row's label, so under `_core_matrix` (featurize all of X, THEN
    split) the feature DEFINITION is a function of the test labels.

    Note which gate catches it: NOT NoLabelLeak — the function never returns y, and permuting y
    does destroy its score, so it is honest by that test. RowIndependent is the one that sees it."""
    from tomato_fl.agent.task import SpectralTask
    from tomato_fl.domain import TomatoSpectraDomain

    with open(os.path.join(CLONE_CACHE, "d1aa67ba5bce2bdb.json"), encoding="utf-8") as f:
        rec = json.load(f)
    assert rec["method"] == "fisher_band_selection" and rec["status"] == "registered"

    task = SpectralTask.from_domain(TomatoSpectraDomain())
    probe = ProbeData.from_task(task, kind="supervised_feature", m=16)
    res = codegen.replay(rec["source"], rec["entrypoint"], rec["kind"], probe, timeout=90)
    assert not res.passed
    assert res.failed_gate.contract.startswith("RowIndependent")
    assert res.failed_gate.evidence["max_abs_dev"] > 1e3


# ====================================================== THE PRE-REGISTERED FALSIFIER
def test_the_suite_CANNOT_tell_a_correct_index_from_a_plausible_wrong_one():
    """Plan risk R2, pre-registered: "take methods with known published definitions and check
    whether the suite separates right from plausible-wrong. If it doesn't, contracts are a
    safety net, not an oracle — and the claim must be reworded."

    It does not. Every corruption below — a changed coefficient, swapped bands, a flipped sign —
    is finite, deterministic, row-independent and non-degenerate, so it registers exactly like
    the published formula. This test asserts the FAILURE on purpose: it is the boundary of the
    contribution, and if someone later makes it pass, that is the discovery, not a broken test.

    The only contract that could catch these is `Reference`, which needs a trusted
    implementation to diff against — precisely what you do not have when generating something
    new. Hence: structure is machine-checked, semantics are not."""
    head = ("import numpy as np\ndef compute(X, wavelengths):\n    eps = 1e-9\n"
            "    X = np.asarray(X, float)\n"
            "    R800 = X[:, int(np.argmin(np.abs(wavelengths - 800)))]\n"
            "    R550 = X[:, int(np.argmin(np.abs(wavelengths - 550)))]\n"
            "    R670 = X[:, int(np.argmin(np.abs(wavelengths - 670)))]\n")
    published = "    v = 1.2 * (1.2 * (R800 - R550) - 2.5 * (R670 - R550))\n"
    corruptions = {
        "coefficient 2.5 -> 1.5": "    v = 1.2 * (1.2 * (R800 - R550) - 1.5 * (R670 - R550))\n",
        "bands 550 <-> 670":      "    v = 1.2 * (1.2 * (R800 - R670) - 2.5 * (R550 - R670))\n",
        "sign flipped":           "    v = -1.2 * (1.2 * (R800 - R550) - 2.5 * (R670 - R550))\n",
    }
    tail = "    return v[:, None], ['MTVI1']\n"
    suite, probe = default_suite("feature"), _probe()

    def _passes(body):
        ns = {}
        exec(head + body + tail, {"np": np}, ns)          # noqa: S102 — test-local, trusted
        return suite.evaluate(ns["compute"], probe).passed

    assert _passes(published), "the real MTVI1 must register"
    for label, body in corruptions.items():
        assert _passes(body), f"unexpected: the suite rejected {label} — investigate, don't celebrate"
