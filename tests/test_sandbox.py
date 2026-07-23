"""Tests for the jail (tomato_fl/agent/sandbox.py). No network, no LLM.

The headline is the defect the predecessor shipped: its timeout covered VALIDATION only, then
it exec'd the validated source back into the parent and called it on real data untimed. So
`test_timeout_kills_a_hang_at_EXECUTION_not_just_validation` is the test that justifies the
rewrite; everything else is the supporting gate behaviour.
"""
import time

import numpy as np
import pytest

from tomato_fl.agent import sandbox
from tomato_fl.agent.contracts import ProbeData

WL = np.linspace(400.0, 1000.0, 40)


def _probe(kind="feature", n=24):
    rng = np.random.default_rng(0)
    X = rng.uniform(0.1, 0.9, (n, WL.size))
    y = np.array([0, 1] * (n // 2))
    return ProbeData.from_arrays(X, WL, y, kind=kind, m=12)


GOOD = ("import numpy as np\n"
        "def compute(X, wavelengths):\n"
        "    X = np.asarray(X, float)\n"
        "    return (X[:, 10] / (X[:, 20] + 1e-9))[:, None], ['ratio']\n")


# ====================================================== THE HEADLINE
def test_timeout_kills_a_hang_at_EXECUTION_not_just_validation():
    """The predecessor's jail had exactly this hole. `sandbox_validate` ran the candidate in a
    subprocess with a timeout; once it passed, `compute_columns` did `restricted_exec(source)`
    in the PARENT and called it on real data with no timeout at all. Code that terminates on a
    12-row probe and loops on 1296 real rows hangs the harness forever, fully certified.

    Both paths must be timed. The validation half is the easy one; the execution half is the
    point."""
    hang = "def compute(X, wavelengths):\n    while True:\n        pass\n"

    v = sandbox.evaluate_sandboxed(hang, "compute", "feature", _probe(), timeout=5)
    assert not v["ok"] and v["stage"] == "timeout"

    t0 = time.time()
    with pytest.raises(sandbox.SandboxError, match="timeout"):
        sandbox.call_sandboxed(hang, "compute", "feature", np.zeros((4, 40)), WL, timeout=5)
    assert time.time() - t0 < 30, "the call returned, but only because the test runner gave up"


def test_no_static_gate_can_catch_the_hang():
    """Why the subprocess is the load-bearing defense and the AST gate is only a filter:
    `while True: pass` is perfectly ordinary Python and passes every static check."""
    hang = "def compute(X, wavelengths):\n    while True:\n        pass\n"
    ok, why = sandbox.ast_gate(hang, "compute", 2)
    assert ok, f"the gate rejected it for the wrong reason ({why}) — the point is that it cannot"


# ====================================================== the denylist collateral fix
def test_str_replace_is_allowed_but_np_load_is_blocked():
    """The predecessor denied bare attribute NAMES, so `"a_b".replace("_","-")` was rejected as
    a banned attribute — it could not distinguish `np.load` (pickle execution) from any other
    object's `.load`. Denying module-QUALIFIED paths keeps the containment and drops the
    collateral."""
    uses_str_replace = ("import numpy as np\n"
                        "def compute(X, wavelengths):\n"
                        "    nm = 'band_10'.replace('_', '-')\n"
                        "    return (X[:, 10] / (X[:, 20] + 1e-9))[:, None], [nm]\n")
    ok, why = sandbox.ast_gate(uses_str_replace, "compute", 2)
    assert ok, f"str.replace must not be collateral damage: {why}"

    ok, why = sandbox.ast_gate(
        "import numpy as np\ndef compute(X, wavelengths):\n    np.load('x.npy')\n    return X[:, :1], ['x']\n",
        "compute", 2)
    assert not ok and "np.load" in why


def test_aliasing_does_not_evade_the_qualified_denylist():
    src = ("import numpy as nump\n"
           "def compute(X, wavelengths):\n    nump.load('x.npy')\n    return X[:, :1], ['x']\n")
    ok, why = sandbox.ast_gate(src, "compute", 2)
    assert not ok and "load" in why


@pytest.mark.parametrize("name", ["save", "load", "fromfile", "memmap", "genfromtxt"])
def test_from_import_of_a_denied_io_name_is_blocked(name):
    """Regression for a hole an audit found: the qualified-path denial only inspects Attribute
    nodes (`np.save`), so `from numpy import save` imported the exact blocked function under a
    bare name and reached it unqualified -- it actually wrote a .npy at runtime. The from-import
    must be denied for the same names."""
    src = (f"from numpy import {name}\n"
           f"def compute(X, wavelengths):\n    {name}\n    return X[:, :1], ['x']\n")
    ok, why = sandbox.ast_gate(src, "compute", 2)
    assert not ok and name in why


def test_wildcard_from_import_is_blocked():
    """`from numpy import *` would drag every denied name in under a bare alias."""
    ok, why = sandbox.ast_gate(
        "from numpy import *\ndef compute(X, wavelengths):\n    return X[:, :1], ['x']\n",
        "compute", 2)
    assert not ok and "*" in why


def test_a_legitimate_from_import_still_passes():
    ok, _ = sandbox.ast_gate(
        "from numpy import argmin, abs\n"
        "def compute(X, wavelengths):\n"
        "    i = int(argmin(abs(wavelengths - 800)))\n    return X[:, [i]], ['band']\n",
        "compute", 2)
    assert ok


# ====================================================== static gate
@pytest.mark.parametrize("src,frag", [
    ("def compute(X, wavelengths):\n    import os\n    return X[:, :1], ['x']\n", "allow-list"),
    ("def compute(X, wavelengths):\n    c = ().__class__.__base__\n    return X[:, :1], ['x']\n", "dunder"),
    ("def compute(X, wavelengths):\n    eval('1+1')\n    return X[:, :1], ['x']\n", "eval"),
    ("def compute(X, wavelengths):\n    open('f').read()\n    return X[:, :1], ['x']\n", "open"),
    ("def compute(X, wavelengths):\n    return X[:, :1], ['x']\ndef helper():\n    pass\n", "exactly 1"),
    ("def compute(X):\n    return X[:, :1], ['x']\n", "positional"),
    ("def other(X, wavelengths):\n    return X[:, :1], ['x']\n", "must be 'compute'"),
    ("async def compute(X, wavelengths):\n    return X[:, :1], ['x']\n", "async"),
    ("@staticmethod\ndef compute(X, wavelengths):\n    return X[:, :1], ['x']\n", "decorator"),
    ("def compute(X, wavelengths)\n", "syntax"),
])
def test_ast_gate_rejects(src, frag):
    ok, why = sandbox.ast_gate(src, "compute", 2)
    assert not ok and frag in why, f"expected {frag!r} in {why!r}"


def test_ast_gate_accepts_a_normal_featurizer():
    assert sandbox.ast_gate(GOOD, "compute", 2)[0]


def test_supervised_arity_is_three():
    src = "def compute(X, y, wavelengths):\n    return X[:, :1], ['x']\n"
    assert sandbox.ast_gate(src, "compute", 3)[0]
    assert not sandbox.ast_gate(src, "compute", 2)[0]


# ====================================================== runtime containment
def test_guarded_import_blocks_os_even_if_the_gate_is_bypassed():
    """Defense in depth: the gate is a filter, not a proof. If source reaches exec anyway,
    the child's __import__ still refuses."""
    with pytest.raises(ImportError, match="blocks"):
        sandbox.load_callable("def compute(X, wavelengths):\n    import os\n    return os\n",
                              "compute")(None, None)


def test_open_is_not_in_the_child_builtins():
    fn = sandbox.load_callable("def compute(X, wavelengths):\n    return open\n", "compute")
    with pytest.raises(NameError):
        fn(None, None)


# ====================================================== the two execution paths
def test_evaluate_sandboxed_runs_the_real_suite_inside_the_jail():
    assert sandbox.evaluate_sandboxed(GOOD, "compute", "feature", _probe())["ok"]

    row_dependent = ("import numpy as np\n"
                     "def compute(X, wavelengths):\n"
                     "    X = np.asarray(X, float)\n"
                     "    return (X - X.mean(0)) / (X.std(0) + 1e-9), ['z%d' % i for i in range(X.shape[1])]\n")
    v = sandbox.evaluate_sandboxed(row_dependent, "compute", "feature", _probe())
    assert not v["ok"] and v["stage"].startswith("RowIndependent")


def test_call_sandboxed_matches_an_in_process_reference():
    rng = np.random.default_rng(1)
    X = rng.uniform(0.2, 0.8, (16, 40))
    F, names = sandbox.call_sandboxed(GOOD, "compute", "feature", X, WL)
    assert names == ["ratio"]
    assert np.allclose(F, (X[:, 10] / (X[:, 20] + 1e-9))[:, None])


def test_child_receives_a_WRITABLE_array():
    """Measured, not theorised: `np.frombuffer` hands back a READ-ONLY view, and pywt (and any
    other Cython lib wanting a writable buffer) raises `buffer source array is read-only`. That
    surfaced as a gate failure and wrongly rejected the cached `wavelet_denoise` — a harness bug
    reported as the candidate's fault, which is the worst kind."""
    src = ("import numpy as np\n"
           "def compute(X, wavelengths):\n"
           "    X = np.asarray(X, float)\n"
           "    X[0, 0] = X[0, 0]        # requires a writable buffer\n"
           "    return X[:, :1], ['x']\n")
    F, _ = sandbox.call_sandboxed(src, "compute", "feature", np.ones((4, 40)), WL)
    assert F.shape == (4, 1)


def test_a_crash_is_a_verdict_not_an_exception():
    boom = "def compute(X, wavelengths):\n    raise RuntimeError('kaboom')\n"
    v = sandbox.evaluate_sandboxed(boom, "compute", "feature", _probe())
    assert not v["ok"]
    with pytest.raises(sandbox.SandboxError):
        sandbox.call_sandboxed(boom, "compute", "feature", np.ones((4, 40)), WL)


def test_ast_rejection_short_circuits_before_spawning():
    v = sandbox.evaluate_sandboxed("import os\ndef compute(X, wavelengths):\n    return X, ['x']\n",
                                   "compute", "feature", _probe())
    assert not v["ok"] and v["stage"] == "ast_gate"


def test_as_suite_result_round_trips_for_the_repair_loop():
    """The repair prompt is built parent-side from the child's JSON, so the reconstruction has
    to carry the failed gate and its evidence."""
    row_dependent = ("import numpy as np\n"
                     "def compute(X, wavelengths):\n"
                     "    X = np.asarray(X, float)\n"
                     "    return (X - X.mean(0)) / (X.std(0) + 1e-9), ['z%d' % i for i in range(X.shape[1])]\n")
    res = sandbox.as_suite_result(
        sandbox.evaluate_sandboxed(row_dependent, "compute", "feature", _probe()))
    assert not res.passed
    assert res.failed_gate.contract.startswith("RowIndependent")
    assert res.failed_gate.evidence.get("max_abs_dev", 0) > 1e-3
    prompt = res.repair_prompt(row_dependent, _probe())
    assert "X.mean(0)" in prompt                        # the model can see its own code
    assert "RowIndependent" in prompt


def test_sandboxed_callable_fits_the_feature_bank_signature():
    fn = sandbox.sandboxed_callable(GOOD, "compute", "feature", WL)
    rng = np.random.default_rng(2)
    X = rng.uniform(0.2, 0.8, (10, 40))
    F, names = fn(X, WL)
    assert F.shape == (10, 1) and names == ["ratio"]


def test_sandboxed_callable_honours_keep_cols():
    two = ("import numpy as np\n"
           "def compute(X, wavelengths):\n"
           "    X = np.asarray(X, float)\n"
           "    return np.column_stack([X[:, 5], X[:, 6]]), ['a', 'b']\n")
    fn = sandbox.sandboxed_callable(two, "compute", "feature", WL, keep_cols=[1])
    F, names = fn(np.ones((4, 40)) * np.arange(40), WL)
    assert F.shape == (4, 1) and names == ["b"]
