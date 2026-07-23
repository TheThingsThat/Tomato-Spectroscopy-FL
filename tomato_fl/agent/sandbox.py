"""Isolation for LLM-authored code. Re-derived, not ported.

THE THREAT MODEL IS UNUSUAL AND WORTH STATING. The method names and descriptions that reach
the generator come from paper abstracts — observed content, not user instructions. So the
generated source is treated as potentially adversarial even though we asked for it.

TWO DEFECTS IN THE PREDECESSOR THIS MODULE EXISTS TO FIX
1. **The jail only covered validation.** `sandbox_validate` ran the candidate in a
   subprocess with `timeout=20`, then — once it passed — `restricted_exec`'d the same
   source back into the PARENT and called it on real data, untimed. A function that
   terminates on a 12-row probe and loops on 1296 real rows (`while resid.std() > tol:`
   converging only on small inputs) hangs the harness forever, having passed every gate.
   Here `evaluate_sandboxed` AND `sandboxed_callable` both spawn; nothing untrusted is
   ever exec'd in this process.
2. **The attribute denylist was a bare-name blocklist.** Banning the string `"replace"`
   rejects `s.replace("a","b")`; banning `"run"` rejects `scipy.optimize`-style `.run`;
   banning `"load"` rejects any user object with a `.load`. It blocked ordinary Python
   while providing no real containment, because a bare-name blocklist cannot tell
   `np.load` (pickle execution) from `mydict.load`. This module denies **module-qualified
   paths** instead: `np.load` is rejected, `s.replace` is not.

WHAT ACTUALLY CONTAINS THE CODE, in order of load-bearingness:
  1. subprocess + wall-clock timeout — the only defense against hangs, segfaults, and
     C-level memory corruption. A pure-Python gate cannot stop `scipy` looping forever.
  2. import allow-list — enumerable and sound. The child's `__import__` enforces it at
     runtime too, so a gate bypass still cannot reach `os`.
  3. dunder ban — `().__class__.__base__.__subclasses__()` is THE sandbox-escape idiom.
     No legitimate DSP code needs a dunder, so this one is sound AND collateral-free.
  4. module-qualified I/O denial — belt and braces for `np.load`'s pickle execution.
The AST gate is a filter, not a proof. If it is bypassed the subprocess still holds.
"""
from __future__ import annotations

import ast
import base64
import builtins
import json
import os
import subprocess
import sys
import tempfile
import traceback
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

import numpy as np

ALLOWED_MODULES = frozenset({"numpy", "scipy", "sklearn", "pywt", "math"})

# Breakout primitives. Every one of these is a *builtin function name* with no legitimate
# use in a pure-numeric routine — unlike the predecessor's list, nothing here is a method
# name that a normal object might also carry.
DENIED_BUILTINS = frozenset({
    "eval", "exec", "compile", "open", "input", "breakpoint", "exit", "quit",
    "globals", "locals", "vars", "getattr", "setattr", "delattr", "help", "dir",
})

# Module-QUALIFIED denials: matched against the dotted path, so `np.load` is blocked while
# `anything_else.load` is untouched. Keys are import roots; values are attribute paths.
DENIED_QUALIFIED = {
    "numpy": frozenset({"load", "loadtxt", "genfromtxt", "fromfile", "save", "savez",
                        "savez_compressed", "savetxt", "tofile", "memmap", "DataSource"}),
    "scipy": frozenset({"io"}),
    "sklearn": frozenset({"datasets"}),
}

MAX_SOURCE_CHARS = 20_000
MAX_AST_NODES = 4_000
DEFAULT_TIMEOUT = 30.0

# Builtins the child may see. Note `print` is absent: the child's stdout IS the result
# channel, so a stray print would corrupt the verdict (the predecessor allowed print and
# had to defend by parsing only the LAST stdout line — a workaround for a self-inflicted
# wound). Denying it is simpler and strictly safer.
_ALLOWED_BUILTINS = (
    "abs", "all", "any", "bool", "callable", "complex", "dict", "divmod", "enumerate",
    "filter", "float", "format", "frozenset", "hash", "int", "isinstance", "issubclass",
    "iter", "len", "list", "map", "max", "min", "next", "pow", "range", "repr", "reversed",
    "round", "set", "slice", "sorted", "str", "sum", "tuple", "zip",
    "ArithmeticError", "AssertionError", "AttributeError", "Exception", "FloatingPointError",
    "IndexError", "KeyError", "MemoryError", "OverflowError", "RuntimeError", "StopIteration",
    "TypeError", "ValueError", "ZeroDivisionError",
)


# --------------------------------------------------------------------------- static gate
def _dotted(node: ast.AST) -> Optional[str]:
    """Resolve `np.linalg.norm` -> "np.linalg.norm"; anything dynamic -> None."""
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return None
    parts.append(node.id)
    return ".".join(reversed(parts))


def _import_roots(tree: ast.AST) -> Dict[str, str]:
    """local alias -> import root, so `import numpy as np` makes `np.load` resolvable."""
    aliases: Dict[str, str] = {}
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            for a in n.names:
                root = a.name.split(".")[0]
                aliases[a.asname or a.name.split(".")[0]] = root
        elif isinstance(n, ast.ImportFrom) and n.module:
            root = n.module.split(".")[0]
            for a in n.names:
                aliases[a.asname or a.name] = root
    return aliases


def ast_gate(source: str, entrypoint: str, n_args: int) -> Tuple[bool, str]:
    """(ok, reason). Structure + allow-listed imports + dunder ban + qualified I/O denial.

    Deliberately NOT checked: bare attribute names. See the module docstring — a bare-name
    blocklist rejects `str.replace` while still failing to contain anything.
    """
    if not isinstance(source, str) or not source.strip():
        return False, "empty source"
    if len(source) > MAX_SOURCE_CHARS:
        return False, f"source is {len(source)} chars (limit {MAX_SOURCE_CHARS})"
    try:
        tree = ast.parse(source)
    except SyntaxError as e:
        return False, f"syntax error: {e}"
    nodes = list(ast.walk(tree))
    if len(nodes) > MAX_AST_NODES:
        return False, f"{len(nodes)} AST nodes (limit {MAX_AST_NODES})"

    funcs = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    if len(funcs) != 1:
        return False, f"expected exactly 1 top-level function, found {len(funcs)}"
    fn = funcs[0]
    if isinstance(fn, ast.AsyncFunctionDef):
        return False, "entrypoint must not be async"
    if fn.name != entrypoint:
        return False, f"top-level function is {fn.name!r}, must be {entrypoint!r}"
    if fn.decorator_list:
        return False, "decorators are not allowed"
    npos = len(getattr(fn.args, "posonlyargs", [])) + len(fn.args.args)
    if npos != n_args:
        return False, f"{entrypoint} takes {npos} positional args, contract requires {n_args}"

    aliases = _import_roots(tree)
    for node in nodes:
        if isinstance(node, (ast.Global, ast.Nonlocal)):
            return False, "global/nonlocal are not allowed"
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name.split(".")[0] not in ALLOWED_MODULES:
                    return False, f"import {a.name!r} is not in the allow-list {sorted(ALLOWED_MODULES)}"
        elif isinstance(node, ast.ImportFrom):
            if node.level != 0:
                return False, "relative imports are not allowed"
            mod = (node.module or "")
            root = mod.split(".")[0]
            if root not in ALLOWED_MODULES:
                return False, f"from {node.module!r} import ... is not in the allow-list"
            # Close the from-import hole: the qualified-path denial below only inspects
            # Attribute nodes (`np.save`), so `from numpy import save` would import the exact
            # blocked function under a bare name and reach it unqualified. An audit demonstrated
            # this actually writing a .npy at runtime. Deny the denied names at the from-import.
            denied = DENIED_QUALIFIED.get(root, frozenset())
            for a in node.names:
                if a.name in denied or a.name == "*":
                    return False, (f"from {mod} import {a.name} is blocked "
                                   f"({'wildcard hides denied I/O names' if a.name == '*' else 'file I/O'})")
        elif isinstance(node, ast.Name):
            if node.id.startswith("__") and node.id.endswith("__"):
                return False, f"dunder name {node.id!r} is not allowed"
            if isinstance(node.ctx, ast.Load) and node.id in DENIED_BUILTINS:
                return False, f"{node.id!r} is not available in the sandbox"
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("__") and node.attr.endswith("__"):
                return False, f"dunder attribute {node.attr!r} is not allowed (escape vector)"
            path = _dotted(node)
            if path:
                head, rest = path.split(".", 1)
                root = aliases.get(head)
                if root in DENIED_QUALIFIED and rest.split(".")[0] in DENIED_QUALIFIED[root]:
                    return False, f"{path!r} performs file I/O and is blocked"
    return True, "ok"


# --------------------------------------------------------------------------- child side
def _guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
    if level != 0 or name.split(".")[0] not in ALLOWED_MODULES:
        raise ImportError(f"the sandbox blocks `import {name}`")
    return __import__(name, globals, locals, fromlist, level)


def load_callable(source: str, entrypoint: str) -> Callable:
    """exec with restricted builtins and return the entrypoint. CHILD-SIDE ONLY.

    Public only so tests can exercise it directly. The parent must never call this on
    untrusted source — that is defect #1 in the module docstring.
    """
    safe = {n: getattr(builtins, n) for n in _ALLOWED_BUILTINS if hasattr(builtins, n)}
    safe["__import__"] = _guarded_import
    ns: Dict[str, Any] = {"__builtins__": safe}
    exec(compile(source, "<generated>", "exec"), ns, ns)   # noqa: S102 — gated + jailed + timed
    fn = ns.get(entrypoint)
    if not callable(fn):
        raise ValueError(f"{entrypoint!r} is not defined after exec")
    return fn


# --------------------------------------------------------------------------- parent side
def _spawn(job: Dict[str, Any], timeout: float, python_exe: Optional[str] = None) -> Dict[str, Any]:
    """Run this file as a child with `job` on stdin; return its verdict dict."""
    try:
        r = subprocess.run([python_exe or sys.executable, os.path.abspath(__file__)],
                           input=json.dumps(job), capture_output=True, text=True,
                           timeout=timeout, env={**os.environ, "PYTHONPATH": _repo_root()})
    except subprocess.TimeoutExpired:
        return {"ok": False, "stage": "timeout",
                "error": f"killed after {timeout}s wall clock — the code does not terminate "
                         f"on this input (an infinite loop is not caught by any static gate)"}
    if r.returncode != 0:
        return {"ok": False, "stage": "crash", "error": f"child exited {r.returncode}",
                "traceback": (r.stderr or "")[-2000:]}
    out = (r.stdout or "").strip()
    if not out:
        return {"ok": False, "stage": "no_output", "error": "child produced no verdict",
                "traceback": (r.stderr or "")[-2000:]}
    try:
        return json.loads(out)
    except Exception as e:                                   # noqa: BLE001
        return {"ok": False, "stage": "bad_output", "error": repr(e), "raw": out[:500]}


def _repo_root() -> str:
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _b64(a: np.ndarray) -> Dict[str, Any]:
    a = np.ascontiguousarray(a)
    return {"b64": base64.b64encode(a.tobytes()).decode(), "shape": list(a.shape),
            "dtype": a.dtype.str}


def _unb64(d: Dict[str, Any]) -> np.ndarray:
    """`.copy()` is load-bearing: `np.frombuffer` returns a READ-ONLY view, which makes any
    library that needs a writable buffer (pywt does) raise `ValueError: buffer source array
    is read-only`. That crash surfaces as a gate failure and reads as the candidate's fault
    when it is the harness's — it wrongly rejected `wavelet_denoise` until this was fixed.
    Handing out a read-only X is also the wrong way to enforce NoInputMutation: that gate
    detects mutation and reports it cleanly, rather than turning it into an opaque crash."""
    a = np.frombuffer(base64.b64decode(d["b64"]), dtype=np.dtype(d["dtype"]))
    return a.reshape(d["shape"]).copy()


def evaluate_sandboxed(source: str, entrypoint: str, kind: str, probe, *,
                       timeout: float = DEFAULT_TIMEOUT, rtol: float = 1e-8,
                       atol: float = 1e-9, python_exe: Optional[str] = None) -> Dict[str, Any]:
    """Run the WHOLE contract suite against untrusted source, inside the jail, once.

    One spawn rather than one-per-gate: the suite re-calls the function ~20 times, and the
    timeout must cover all of it anyway. Returns a JSON-able mirror of `SuiteResult`.
    """
    ok, why = ast_gate(source, entrypoint, _n_args_for(kind))
    if not ok:
        return {"ok": False, "stage": "ast_gate", "error": why, "verdicts": []}
    job = {"op": "evaluate", "source": source, "entrypoint": entrypoint, "kind": kind,
           "rtol": rtol, "atol": atol,
           "X": _b64(np.asarray(probe.X, float)),
           "wavelengths": _b64(np.asarray(probe.wavelengths, float)),
           "y": None if probe.y is None else _b64(np.asarray(probe.y)),
           "pathological": dict(probe.pathological)}
    return _spawn(job, timeout, python_exe)


def call_sandboxed(source: str, entrypoint: str, kind: str, X, wavelengths, y=None, *,
                   timeout: float = DEFAULT_TIMEOUT,
                   python_exe: Optional[str] = None) -> Tuple[np.ndarray, Optional[list]]:
    """Execute validated code on REAL data — still in the jail, still timed.

    This is the call the predecessor made in-process. Raises `SandboxError` on timeout or
    crash rather than hanging the run.
    """
    ok, why = ast_gate(source, entrypoint, _n_args_for(kind))
    if not ok:
        raise SandboxError(f"ast_gate: {why}")
    job = {"op": "call", "source": source, "entrypoint": entrypoint, "kind": kind,
           "X": _b64(np.asarray(X, float)),
           "wavelengths": _b64(np.asarray(wavelengths, float)),
           "y": None if y is None else _b64(np.asarray(y))}
    v = _spawn(job, timeout, python_exe)
    if not v.get("ok"):
        raise SandboxError(f"{v.get('stage')}: {v.get('error')}")
    return _unb64(v["F"]), v.get("names")


def sandboxed_callable(source: str, entrypoint: str, kind: str, wavelengths, *,
                       keep_cols: Optional[Sequence[int]] = None,
                       timeout: float = DEFAULT_TIMEOUT) -> Callable:
    """A jailed `f(X, wl)` / `f(X, y, wl)` the harness can drop into a FeatureBank."""
    wl_baked = np.asarray(wavelengths, float)

    def feature(X, wl=None, y=None):
        F, names = call_sandboxed(source, entrypoint, kind, X,
                                  wl_baked if wl is None else wl, y, timeout=timeout)
        if keep_cols is not None:
            F = F[:, list(keep_cols)]
            names = [names[i] for i in keep_cols] if names else None
        return F, names

    if kind == "supervised_feature":
        return lambda X, y, wl: feature(X, wl, y)
    return lambda X, wl: feature(X, wl)


class SandboxError(RuntimeError):
    """Untrusted code failed to produce a result (timeout, crash, or gate rejection)."""


def _n_args_for(kind: str) -> int:
    return 3 if kind == "supervised_feature" else 2


# --------------------------------------------------------------------------- entrypoint
def _child() -> None:
    job = json.loads(sys.stdin.read())
    src, entry, kind = job["source"], job["entrypoint"], job["kind"]
    ok, why = ast_gate(src, entry, _n_args_for(kind))       # re-gate: never trust the parent's word
    if not ok:
        print(json.dumps({"ok": False, "stage": "ast_gate", "error": why})); return
    try:
        fn = load_callable(src, entry)
    except Exception:                                        # noqa: BLE001
        print(json.dumps({"ok": False, "stage": "exec", "error": "source failed to exec",
                          "traceback": traceback.format_exc()[-2000:]})); return

    X = _unb64(job["X"])
    wl = _unb64(job["wavelengths"])
    y = None if job.get("y") is None else _unb64(job["y"])

    if job["op"] == "call":
        try:
            out = fn(X, y, wl) if kind == "supervised_feature" else fn(X, wl)
        except Exception:                                    # noqa: BLE001
            print(json.dumps({"ok": False, "stage": "run", "error": "raised on real data",
                              "traceback": traceback.format_exc()[-2000:]})); return
        F = np.asarray(out[0] if isinstance(out, tuple) else out, dtype=float)
        names = list(out[1]) if isinstance(out, tuple) and len(out) > 1 and out[1] is not None else None
        print(json.dumps({"ok": True, "F": _b64(F), "names": names})); return

    # op == "evaluate": build the probe and run the real suite in here.
    from tomato_fl.agent.contracts import ProbeData, default_suite

    probe = ProbeData(X=X, wavelengths=wl, y=y, kind=kind,
                      pathological={k: int(v) for k, v in (job.get("pathological") or {}).items()})
    res = default_suite(kind, rtol=job.get("rtol", 1e-8), atol=job.get("atol", 1e-9)).evaluate(fn, probe)
    print(json.dumps({
        "ok": res.passed,
        "stage": None if res.passed else res.failed_gate.contract,
        "error": None if res.passed else res.failed_gate.detail,
        "verdicts": [{"contract": v.contract, "severity": v.severity, "ok": v.ok,
                      "detail": v.detail, "evidence": _jsonable(v.evidence),
                      "score": _num(v.score)} for v in res.verdicts],
        "scores": {k: _num(v) for k, v in res.scores.items()},
    }))


def _num(x):
    if x is None:
        return None
    x = float(x)
    return None if not np.isfinite(x) else x


def _jsonable(obj):
    """Evidence dicts carry numpy scalars; json.dumps chokes on them."""
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return _num(obj)
    if isinstance(obj, np.ndarray):
        return _jsonable(obj.tolist())
    if isinstance(obj, (str, int, bool)) or obj is None:
        return obj
    if isinstance(obj, float):
        return _num(obj)
    return str(obj)


def as_suite_result(verdict: Dict[str, Any]):
    """Rebuild a `SuiteResult` parent-side from the child's JSON, so the repair loop can call
    `.repair_prompt(prev_source, probe)` on a sandboxed evaluation exactly as on a local one."""
    from tomato_fl.agent.contracts import SuiteResult, Verdict

    vs = [Verdict(contract=d["contract"], severity=d["severity"], ok=d["ok"],
                  detail=d.get("detail", ""), evidence=d.get("evidence") or {},
                  score=d.get("score"))
          for d in verdict.get("verdicts", [])]
    failed = next((v for v in vs if not v.ok and v.severity == "gate"), None)
    if failed is None and not verdict.get("ok"):
        # ast_gate / timeout / crash: no Verdict list, but the loop still needs a failure.
        failed = Verdict(contract=str(verdict.get("stage") or "Sandbox"), severity="gate", ok=False,
                         detail=str(verdict.get("error") or "rejected before any gate ran"),
                         evidence={k: verdict[k] for k in ("traceback", "raw") if k in verdict})
        vs = [failed]
    return SuiteResult(passed=bool(verdict.get("ok")), verdicts=vs, failed_gate=failed,
                       scores={k: v for k, v in (verdict.get("scores") or {}).items() if v is not None})


if __name__ == "__main__":
    _child()
