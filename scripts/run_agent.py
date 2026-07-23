"""Phase 7 — one entrypoint: raw spectra + a free-text question -> a federated result.

    python scripts/run_agent.py --data <csv> --question "which cows have mastitis?" \
        --target SCC --groups SET --spectra-prefix Trans_Tot_ --wavelength-range 960 1690
    python scripts/run_agent.py --domain tomato --question "which leaves are infected?"

WHAT IS AND IS NOT BEING CLAIMED.
  * Task-agnostic: the question, the target column and the class naming are inputs. Milk alone
    carries five lab targets (Fat/Prot/Lact/Urea/SCC) on ONE set of spectra, so five genuinely
    different chemistries share one pipeline; tomato bacterial spot is a sixth task on a second
    modality.
  * NOT modality-agnostic. `registry.resolve` refuses a grid no curated bank covers. There is
    no Raman or SWIR data on this machine, so a modality-agnostic claim would have zero rows
    behind it. The refusal is not a limitation to apologise for — it is what stops
    `features._R` (argmin, no range guard) from returning the nearest EDGE band and computing
    a physically meaningless number that gates, fits and reports exactly like a real one.

THE PIPELINE, AND WHERE EACH EARLIER PHASE PAYS OFF.
    ingest ------------- CSV -> SpectralTask (Phase 2). Ascending grid enforced.
    resolve ------------ grid -> curated bank (registry). Milk's is built through the
                         port-locked evaluator (Phase 3), which until now had no caller.
    VERIFY ------------- the bank faces the SAME contract suite as generated code (Phase 1).
                         A curated bank that cannot pass the gates it judges candidates by is
                         a double standard, so it is checked here, in production, every run.
    fit ---------------- fedavg logistic / federated ELM (Phase 5) / centralized reference,
                         fitted on the bank's full subset.
    gate --------------- transfer-safety anchors, computed on the TRAINING FOLDS ONLY.
                         REPORT-ONLY, and the ordering above is deliberate: the anchors do NOT
                         filter the features the models fit on, and they are computed AFTER the
                         fits. They answer "which features does no held-out client invert?" --
                         a diagnostic, not a feature selector. An earlier version of this header
                         advertised "a federated, GATED result" and listed gate before fit.
                         Both were false.
    report ------------- JSON + a table.

THE ONE CHANGE THAT MATTERS vs the predecessor: `train_idx` for the transfer gate comes from
the fold's training clients, not `ds.client_indices()` (ALL rows, pre-split). The old path
chose which features are "transfer-safe" using the held-out tray's own labels.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from tomato_fl.agent import registry
from tomato_fl.agent.contracts import ProbeData, default_suite
from tomato_fl.agent.predictors import fit_elm_proba
from tomato_fl.agent.task import EvalProtocol, SpectralTask, core_matrix
from tomato_fl.anchors import consistent_features


# --------------------------------------------------------------------------- ingest
def _is_num(s: str) -> bool:
    try:
        float(s)
        return True
    except Exception:
        return False


def load_csv_task(path: str, *, target: str, groups: str, question: str = "",
                  spectra_prefix: Optional[str] = None,
                  wavelength_range: Optional[Tuple[float, float]] = None,
                  target_thresh: Optional[float] = None,
                  name: Optional[str] = None) -> Tuple[SpectralTask, dict]:
    """A generic spectral CSV -> SpectralTask. No domain class, no hardcoded columns.

    Two ways the grid can arrive, and the second one is an honest limitation rather than a
    convenience: either the spectral columns are NAMED by wavelength ("1024.5"), or they share
    a prefix and the caller supplies `--wavelength-range`. The milk CSV is the second kind —
    its 256 columns are `Trans_Tot_1..256`, carrying no band centres at all, which is why
    `MilkNIRDomain` synthesises `linspace(960, 1690, n)` (domain.py:411). That assumed-uniform
    grid is an ASSUMPTION every milk band-nm resolves against; it is recorded in the report
    rather than hidden.
    """
    with open(path, newline="", encoding="utf-8-sig") as f:
        rdr = csv.reader(f)
        hdr = next(rdr)
        rows = [r for r in rdr if any(c.strip() for c in r)]

    if spectra_prefix:
        cols = [(h, i) for i, h in enumerate(hdr) if h.startswith(spectra_prefix)]

        def _suffix(hi):
            m = re.search(r"(\d+)\s*$", hi[0])
            return int(m.group(1)) if m else 0

        cols.sort(key=_suffix)                      # numeric, not lexical: _10 before _9
        if not cols:
            raise SystemExit(f"no columns start with {spectra_prefix!r}")
        if not wavelength_range:
            raise SystemExit(
                f"columns {spectra_prefix!r}* carry no band centres in their names, so "
                f"--wavelength-range LO HI is required. Guessing the grid would silently "
                f"mis-place every band-nm lookup downstream.")
        lo, hi = wavelength_range
        wl = np.linspace(float(lo), float(hi), len(cols))
        grid_source = f"ASSUMED uniform linspace({lo:g}, {hi:g}, {len(cols)}) — not in the file"
    else:
        cols = [(h, i) for i, h in enumerate(hdr) if _is_num(h)]
        if len(cols) < 2:
            raise SystemExit("no wavelength-named spectral columns found; pass --spectra-prefix")
        cols.sort(key=lambda hi: float(hi[0]))
        wl = np.array([float(h) for h, _ in cols], float)
        grid_source = "read from the column names"

    for need in (target, groups):
        if need not in hdr:
            raise SystemExit(f"column {need!r} not in the CSV. Available non-spectral columns: "
                             f"{[h for h, _ in [(h, i) for i, h in enumerate(hdr)] if not _is_num(h) and not (spectra_prefix and h.startswith(spectra_prefix))][:14]}")
    ti, gi = hdr.index(target), hdr.index(groups)
    idx = [i for _, i in cols]

    X, tv, gv = [], [], []
    for r in rows:
        try:
            xs = [float(r[i]) for i in idx]
            t = float(r[ti])
        except (ValueError, IndexError):
            continue                                 # a row missing this target is not this task's row
        if not (np.all(np.isfinite(xs)) and np.isfinite(t)):
            continue
        X.append(xs); tv.append(t); gv.append(str(r[gi]).strip())
    X = np.asarray(X, float); tv = np.asarray(tv, float); gv = np.asarray(gv)
    if len(X) < 20:
        raise SystemExit(f"only {len(X)} usable rows after dropping non-finite spectra/targets")

    # Binarise at the median: the honest default for a continuous assay, because it is the only
    # split that does not smuggle in a clinical prior.
    #
    # It does NOT guarantee balance, and an earlier version of this comment claimed it did.
    # `tv > thr` is strict, so every sample TIED at the median falls to class 0 — and a coarsely
    # quantised assay is nearly all ties. Measured on this CSV: Fat (333 distinct values) lands
    # at 0.497, but Urea (36 distinct values, 97 samples exactly ON the median) lands at 0.435.
    # So chance for Urea is its MAJORITY baseline 0.565, not 0.5. Reporting accuracy against 0.5
    # for every target would have scored Urea's 0.570 as "above chance" when it is exactly AT
    # baseline. `majority_baseline` goes in the report for this reason; read accuracy against it.
    thr = float(np.median(tv)) if target_thresh is None else float(target_thresh)
    y = (tv > thr).astype(int)
    if len(set(y.tolist())) < 2:
        raise SystemExit(f"threshold {thr:g} on {target!r} leaves one class")
    n_tied = int((tv == thr).sum())

    meta = {"csv": os.path.abspath(path), "target": target, "target_threshold": thr,
            "threshold_rule": "median" if target_thresh is None else "caller-supplied",
            "groups_column": groups, "n_rows": int(len(X)), "n_bands": int(len(wl)),
            "grid_source": grid_source, "class_balance": float(y.mean()),
            "majority_baseline": float(max(y.mean(), 1.0 - y.mean())),
            "n_tied_at_threshold": n_tied,
            "n_distinct_target_values": int(len(set(tv.tolist()))),
            "target_min": float(tv.min()), "target_median": float(np.median(tv)),
            "target_max": float(tv.max())}
    task = SpectralTask(X=X, wavelengths=wl, y=y, groups=gv,
                        name=name or f"{os.path.basename(path)}:{target}",
                        # a DICT, not a tuple. SpectralTask.labels does class_names.get(0), and
                        # __post_init__ type-checks nothing, so a tuple is accepted silently at
                        # construction and only detonates later inside the path that feeds
                        # gate_and_template(labels=...). from_domain builds a dict; match it.
                        class_names={0: f"low_{target}", 1: f"high_{target}"},
                        question=question)
    return task, meta


def load_domain_task(domain: str, question: str = "") -> Tuple[SpectralTask, dict]:
    """The second front door: an existing loader. The tomato data is a directory of per-tray
    CSVs, not one table, so it cannot come through `--data`. Everything AFTER ingest is the
    same code — which is exactly the scope of the task-agnostic claim."""
    from tomato_fl.domain import TomatoSpectraDomain

    doms = {"tomato": TomatoSpectraDomain}
    if domain not in doms:
        raise SystemExit(f"unknown --domain {domain!r}; known: {sorted(doms)}")
    task = SpectralTask.from_domain(doms[domain](), question=question)
    bal = float(np.asarray(task.y).mean())
    return task, {"domain": domain, "n_rows": int(len(task.X)),
                  "n_bands": int(len(task.wavelengths)),
                  "grid_source": "instrument grid from the loader",
                  "class_balance": bal, "majority_baseline": max(bal, 1.0 - bal),
                  "target": "bacterial_spot", "threshold_rule": "native binary label"}


# --------------------------------------------------------------------------- verify the bank
def verify_bank(task: SpectralTask, bank, *, m: int = 24, seed: int = 0) -> dict:
    """Judge the CURATED bank by the same suite that judges generated code.

    Not ceremony. `_core_matrix` featurizes ALL of X and only then splits, which is
    leakage-clean only because every featurizer happens to be row-independent — and until
    Phase 1 nothing checked it. Re-checking here means the invariant holds for the data in
    front of us, not just for the fixtures in the test suite.
    """
    probe = ProbeData.from_task(task, kind="feature", m=m, seed=seed)
    res = default_suite("feature").evaluate(lambda X, wl: bank.compute(X, wl), probe)
    return {"passed": bool(res.passed),
            "gates": [v.contract for v in res.verdicts],
            "failed": None if res.passed else res.failed_gate.contract,
            "detail": None if res.passed else res.failed_gate.detail}


# --------------------------------------------------------------------------- methods
def _fit_logistic(F, y, tr_idx):
    if len(set(y[tr_idx].tolist())) < 2:
        return None
    mu, sd = F[tr_idx].mean(0), F[tr_idx].std(0) + 1e-9
    m = LogisticRegression(max_iter=5000).fit((F[tr_idx] - mu) / sd, y[tr_idx])
    return lambda Z: m.predict_proba((Z - mu) / sd)


def _fedavg_logistic(F, y, tr: Dict[str, np.ndarray]):
    """One-shot coefficient averaging, weighted by client n — the R45 canonical bar."""
    parts, ws = [], []
    mu = np.mean([F[i].mean(0) for i in tr.values()], axis=0)
    sd = np.mean([F[i].std(0) for i in tr.values()], axis=0) + 1e-9
    for idx in tr.values():
        if len(set(y[idx].tolist())) < 2:
            continue
        m = LogisticRegression(max_iter=5000).fit((F[idx] - mu) / sd, y[idx])
        parts.append((m.coef_.ravel().copy(), float(m.intercept_[0])))
        ws.append(len(idx))
    if not parts:
        return None
    w = np.asarray(ws, float); w /= w.sum()
    coef = np.sum([wi * c for wi, (c, _) in zip(w, parts)], axis=0)
    b = float(np.sum([wi * bi for wi, (_, bi) in zip(w, parts)]))

    def proba(Z):
        z = ((Z - mu) / sd) @ coef + b
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
        return np.column_stack([1 - p, p])

    return proba


def _score(proba, F, y, test_idx) -> dict:
    if proba is None:
        return {"acc": float("nan"), "auc": float("nan")}
    P = np.asarray(proba(F[test_idx]), float)
    yt = y[test_idx]
    acc = float((P.argmax(1) == yt).mean())
    auc = float(roc_auc_score(yt, P[:, 1])) if len(set(yt.tolist())) == 2 else float("nan")
    return {"acc": acc, "auc": auc}


# --------------------------------------------------------------------------- the gate
def transfer_gate(Fc: np.ndarray, y, subset: List[str], tr: Dict[str, np.ndarray],
                  min_margin: float = 0.05) -> dict:
    """Unanimous cross-client AUC-sign agreement, computed on TRAINING clients ONLY.

    The predecessor passed `ds.client_indices()` — every row, before the split — so the gate
    picked "transfer-safe" features using the held-out client's own labels. Feeding only the
    fold's training clients closes that.
    """
    y = np.asarray(y)
    # consistent_features wants {client: (F_rows, y_rows)} — the ROWS, already sliced. Passing
    # each client's TRAIN rows is what confines the gate to the training folds.
    dual = {c: (Fc[i], y[i]) for c, i in tr.items() if len(set(y[i].tolist())) == 2}
    if len(dual) < 2:
        return {"anchors": [], "n_train_clients": len(dual),
                "note": "fewer than 2 dual-class training clients: unanimity is undefined"}
    keep = consistent_features(dual, list(subset), list(subset), min_margin=min_margin)
    return {"anchors": list(keep), "n_train_clients": len(dual),
            "n_candidates": len(subset), "min_margin": min_margin}


# --------------------------------------------------------------------------- LLM framing
FRAME_PROMPT = """You are helping set up a spectroscopy classification experiment.

INSTRUMENT: {n_bands} bands spanning {lo:.0f}-{hi:.0f} nm ({modality}: {mod_desc}).
AVAILABLE LAB REFERENCE COLUMNS: {targets}
USER'S QUESTION: {question}

Answer with ONLY a JSON object, no prose, no code fences:
{{"target": "<exactly one column name from the list above>",
  "negative_class": "<short label for the low/absent group>",
  "positive_class": "<short label for the high/present group>",
  "detectable": "<yes|weak|no>",
  "why": "<one sentence: which molecular overtone bands in THIS wavelength range carry this
           analyte, or why none do>"}}"""


def frame_with_llm(question: str, targets: Sequence[str], wl: np.ndarray, modality,
                   model: str, mock: bool = False) -> Optional[dict]:
    """Turn a free-text question into (target, class names, a physical rationale).

    `detectable` is asked for BEFORE any accuracy is measured, which makes it a prediction and
    not a rationalisation. It is recorded next to the result so the two can be compared.
    """
    from tomato_fl.black_box_llm import BlackBoxLLM

    llm = BlackBoxLLM(model=model, mock=mock, temperature=0.0, max_tokens=3000)
    prompt = FRAME_PROMPT.format(n_bands=len(wl), lo=wl.min(), hi=wl.max(),
                                 modality=modality.key, mod_desc=modality.description,
                                 targets=", ".join(targets), question=question)
    try:
        txt = llm.complete(prompt)
    except Exception as e:                                    # noqa: BLE001
        return {"error": f"{type(e).__name__}: {str(e)[:160]}"}
    m = re.search(r"\{.*\}", txt or "", re.DOTALL)
    if not m:
        return {"error": "no JSON object in the reply", "raw": (txt or "")[:200]}
    try:
        out = json.loads(m.group(0))
    except Exception as e:                                    # noqa: BLE001
        return {"error": f"unparseable JSON: {e}", "raw": m.group(0)[:200]}
    if out.get("target") not in list(targets):
        out["error"] = f"model chose {out.get('target')!r}, not one of {list(targets)}"
    return out


# --------------------------------------------------------------------------- run
def run_task(task: SpectralTask, meta: dict, *, seeds=(0, 1, 2), min_margin=0.05) -> dict:
    bank, modality = registry.bank_for(task)
    verdict = verify_bank(task, bank)
    if not verdict["passed"]:
        # A curated bank that fails the suite is a real defect, not a nuisance to route around.
        return {"meta": meta, "modality": modality.key, "bank_contract": verdict,
                "error": "the curated bank FAILED its own contract suite"}

    F, names, subset, Fc, y, groups, ci = core_matrix(task, bank)
    clients = task.clients()
    out = {"meta": meta, "modality": modality.key, "bank": type(bank).__name__,
           "bank_contract": verdict, "n_features": int(F.shape[1]),
           "subset": list(subset), "clients": list(clients),
           "dropped_specs": [d["name"] for d in getattr(bank, "dropped", [])]}

    # ---- in-federation (per-client 70/30, test_size=0.3): "can it learn this at all?"
    inf = {}
    for seed in seeds:
        fold = EvalProtocol.in_fed(task, seed=seed)
        for label, proba in (("fedavg_logistic", _fedavg_logistic(Fc, y, fold.tr)),
                             ("centralized_logistic", _fit_logistic(Fc, y, fold.train_pool)),
                             ("fed_elm", fit_elm_proba(Fc, y, fold.tr, fold.clients, seed=seed))):
            inf.setdefault(label, []).append(_score(proba, Fc, y, fold.test_idx))
    out["in_fed"] = {k: {"acc": float(np.mean([s["acc"] for s in v])),
                         "acc_sd": float(np.std([s["acc"] for s in v])),
                         "auc": float(np.nanmean([s["auc"] for s in v]))}
                     for k, v in inf.items()}

    # ---- cold leave-one-client-out: "does it survive a client it never saw?"
    #
    # TWO error bars live here and they are NOT the same quantity. An earlier version std'd one
    # flattened seeds x folds list and printed it in the same "+-" column as the in-fed SEED sd.
    # On tomato that rendered "0.758 +- 0.117" as though it were seed noise, when it is actually
    # the Tray1 concept inversion (0.567) against the other trays (~0.85) -- the project's
    # headline finding, mislabelled as an error bar.
    #
    # And at cold_loto's default train_frac=1.0 the fold construction never consumes `seed`
    # (task.py:138-139), so every seed yields byte-identical folds. fedavg_logistic is
    # deterministic given a fold, so its per-seed scores are exact copies and its seed_sd is 0
    # by construction -- correct, and now visibly so. Only fed_elm (random hidden weights)
    # genuinely varies with seed.
    per_client = {}
    for seed in seeds:
        for fold in EvalProtocol.cold_loto(task, seed=seed):
            for label, proba in (("fedavg_logistic", _fedavg_logistic(Fc, y, fold.tr)),
                                 ("fed_elm", fit_elm_proba(Fc, y, fold.tr, fold.clients, seed=seed))):
                sc = _score(proba, Fc, y, fold.test_idx)
                per_client.setdefault(label, {}).setdefault(fold.held, []).append(sc)
            if seed == seeds[0]:
                out.setdefault("gate_per_fold", {})[fold.held] = \
                    transfer_gate(Fc, y, list(subset), fold.tr, min_margin)

    out["cold_loto"] = {}
    for label, byc in per_client.items():
        per_fold = {c: float(np.mean([s["acc"] for s in v])) for c, v in byc.items()}
        within = [float(np.std([s["acc"] for s in v])) for v in byc.values()]
        out["cold_loto"][label] = {
            "acc": float(np.mean(list(per_fold.values()))),                  # mean over CLIENTS
            "seed_sd": float(np.mean(within)),                               # per fold, over seeds
            "between_client_sd": float(np.std(list(per_fold.values()))),     # the SHIFT spread
            "worst_client": min(per_fold, key=per_fold.get),
            "worst_client_acc": float(min(per_fold.values())),
            "auc": float(np.nanmean([s["auc"] for v in byc.values() for s in v])),
        }
    out["cold_per_client"] = {k: {c: float(np.mean([s["acc"] for s in v])) for c, v in d.items()}
                              for k, d in per_client.items()}
    out["cold_folds_depend_on_seed"] = False    # train_frac=1.0 -> folds are seed-independent

    # anchors that survive EVERY fold: the features whose direction no held-out client flips
    folds = out.get("gate_per_fold", {})
    if folds:
        sets = [set(g["anchors"]) for g in folds.values()]
        out["anchors_all_folds"] = sorted(set.intersection(*sets)) if sets else []
        out["anchors_any_fold"] = sorted(set.union(*sets)) if sets else []
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--data", help="a spectral CSV: one row per sample")
    src.add_argument("--domain", help="an existing loader (tomato)")
    ap.add_argument("--question", default="", help="free text: what do you want to know?")
    ap.add_argument("--target", help="the lab reference column to classify on")
    ap.add_argument("--groups", help="the column that names the federated client")
    ap.add_argument("--spectra-prefix", help="e.g. Trans_Tot_ when columns are not wavelength-named")
    ap.add_argument("--wavelength-range", nargs=2, type=float, metavar=("LO", "HI"),
                    help="required with --spectra-prefix: the grid the columns span, in nm")
    ap.add_argument("--target-thresh", type=float, help="binarisation cutoff (default: median)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--min-margin", type=float, default=0.05)
    ap.add_argument("--llm", action="store_true", help="ask the model to frame the question")
    ap.add_argument("--llm-model", default="gpt-oss-120b")
    ap.add_argument("--mock-llm", action="store_true")
    ap.add_argument("--out", default=None, help="write the report JSON here")
    a = ap.parse_args()

    t0 = time.time()
    if a.domain:
        task, meta = load_domain_task(a.domain, a.question)
    else:
        if not (a.target and a.groups):
            raise SystemExit("--data requires --target and --groups")
        task, meta = load_csv_task(a.data, target=a.target, groups=a.groups,
                                   question=a.question, spectra_prefix=a.spectra_prefix,
                                   wavelength_range=tuple(a.wavelength_range) if a.wavelength_range else None,
                                   target_thresh=a.target_thresh)
    meta["question"] = a.question
    wl = np.asarray(task.wavelengths, float)

    try:
        modality = registry.resolve(task)
    except registry.NoBankForGrid as e:
        print("REFUSED:", e)
        raise SystemExit(2)

    print("task      : %s" % task.name)
    print("question  : %s" % (a.question or "(none)"))
    print("data      : n=%d, %d bands, %.0f-%.0f nm  [%s]"
          % (meta["n_rows"], meta["n_bands"], wl.min(), wl.max(), meta["grid_source"]))
    print("modality  : %s  (%s)" % (modality.key, modality.description))
    print("balance   : %.3f positive -> majority baseline %.3f  (%s)"
          % (meta["class_balance"], meta["majority_baseline"],
             "chance is NOT 0.5 for this target" if abs(meta["majority_baseline"] - 0.5) > 0.02
             else "chance ~ 0.5"))

    if a.llm:
        frame = frame_with_llm(a.question, [meta.get("target", "?")], wl, modality,
                               a.llm_model, mock=a.mock_llm)
        meta["llm_framing"] = frame
        print("llm frame : %s" % json.dumps(frame)[:200])

    rep = run_task(task, meta, seeds=tuple(a.seeds), min_margin=a.min_margin)
    rep["elapsed_s"] = round(time.time() - t0, 1)

    if "error" in rep:
        print("\nERROR: %s\n  %s" % (rep["error"], rep["bank_contract"]))
    else:
        print("bank      : %s -> %d features, subset %d, contract %s"
              % (rep["bank"], rep["n_features"], len(rep["subset"]),
                 "PASS" if rep["bank_contract"]["passed"] else "FAIL"))
        base = meta["majority_baseline"]
        print("\n  majority baseline for this target: %.3f  -- read every accuracy against THIS,"
              " not against 0.5" % base)
        print("  %-22s %-18s %-7s %-18s %s"
              % ("method", "in-fed (seed sd)", "lift", "cold mean (seed sd)", "worst client"))
        for m in ("fedavg_logistic", "fed_elm", "centralized_logistic"):
            i = rep["in_fed"].get(m, {})
            c = rep["cold_loto"].get(m, {})
            print("  %-22s %-18s %-7s %-18s %s"
                  % (m,
                     "%.3f +- %.3f" % (i["acc"], i["acc_sd"]) if i else "-",
                     "%+.3f" % (i["acc"] - base) if i else "-",
                     "%.3f +- %.3f" % (c["acc"], c["seed_sd"]) if c else "-",
                     "%s %.3f  (between-client sd %.3f)"
                     % (c["worst_client"], c["worst_client_acc"], c["between_client_sd"])
                     if c else "-"))
        print("\n  anchors (unanimous on EVERY fold, REPORT-ONLY -- not fitted on): %s"
              % (rep.get("anchors_all_folds") or "none"))

    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(rep, f, indent=2, default=str)
        print("\nwrote %s" % a.out)


if __name__ == "__main__":
    main()
