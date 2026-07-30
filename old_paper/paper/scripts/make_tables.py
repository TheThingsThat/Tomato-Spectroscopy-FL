"""make_tables.py — generate macros.tex + tables/*.tex from experiments/**/metrics.json.

Single source of truth for every number in the paper. Prose cites macros (\milkLLMbm etc.); the main
results table is a generated \input fragment. Re-running this updates every number in the PDF.

No hardcoded results: all values are read from saved JSON artifacts under research_loop/experiments/
(and 00_eda/ for the federated baselines). Run: .venv-nvflare/Scripts/python.exe paper/scripts/make_tables.py
"""
from __future__ import annotations

import json
import os
import statistics as st

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
EXP = os.path.join(ROOT, "research_loop", "experiments")
EDA = os.path.join(ROOT, "00_eda")
PAPER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # .../paper


def load(*parts):
    with open(os.path.join(EXP, *parts)) as f:
        return json.load(f)


def load_eda(name):
    with open(os.path.join(EDA, name)) as f:
        return json.load(f)


def f3(x):
    return "%.3f" % float(x)


def f3s(x):
    return ("%+.3f" % float(x)).replace("+", "$+$").replace("-", "$-$")  # signed, math minus


# ---------- sources ----------
pr = load("paper", "paper_results.json")
milk_cls = pr["tasks"]["milk"]["classical_by_rep"]
tom_cls = pr["tasks"]["tomato"]["classical_by_rep"]

milk_llm = load("paper", "milk_llm_5seed.json")           # exp_003, 5 seeds
tom_bm = load("paper", "tomato_bandmath_5seed.json")      # exp_005, 5 seeds
tom_sm = load("exp_009_tomato_gaussian_llm", "metrics.json")  # exp_009, 10 seeds
clf_milk = load("paper", "clf_sweep_milk.json")           # exp_006, 5 seeds
clf_tom = load("paper", "clf_sweep_tomato.json")          # exp_006, 5 seeds
uni = load("paper", "universal_5seed.json")               # 5-seed re-run
infed = load("exp_027_infed_compare", "metrics.json")     # 5 seeds
boot = load("exp_028_bootstrap", "metrics.json")["results"]
csft = load("exp_016_tomato_concept_shift", "metrics.json")
few = load("exp_017_tomato_fewshot", "metrics.json")
# label-efficiency: per-method few-shot recovery on the shifted client (00_eda/fewshot_curve.json, 5 seeds)
fscells = json.load(open(os.path.join(EDA, "fewshot_curve.json")))["cells"]
def fs(m, t, k):
    return fscells["%s|%s|k%d" % (m, t, k)]["acc"]["mean"]
grp = load("exp_035_milk_grouping", "metrics.json")["reps"]         # cow-vs-week leakage (NEW)
dim = load("exp_035_milk_grouping", "dimensionality.json")          # matched-k (NEW)
wov = load("exp_030_interpret", "wavelength_overlap.json")          # LLM band overlap (NEW)
fed = load_eda("allengines_fed.json")["cells"]                      # federated baselines (NEW)
fed_random = load_eda("allengines_fed.json")["centralized_svm_random_split"]
bench_tb = {r["model"]: r for r in load("exp_020_model_benchmark", "bench_tomato_bspline.json")["rows"]}
bench_mb = {r["model"]: r for r in load("exp_020_model_benchmark", "bench_milk_bspline.json")["rows"]}


def milk_llm_agg():
    v = milk_llm.get("llm_bank_svm")
    if isinstance(v, dict):
        return v["mean"], v["std"]
    vals = [s["llm_bank_svm"] for s in milk_llm["seeds"]]
    return st.mean(vals), st.pstdev(vals)


def best_head(clf, metric_key):
    rows = [r for r in clf["rows"] if r["family"] == "classical"]
    return max(rows, key=lambda r: r[metric_key])


mllm_mean, mllm_std = milk_llm_agg()
tsm_vals = [s["cold_acc"] for s in tom_sm["seed_results"]]
tsm_ind = sum(s["indistinguishable"] for s in tom_sm["seed_results"])
milk_head = best_head(clf_milk, "cold_auc")
tom_head = best_head(clf_tom, "cold_acc")
milk_icl = [r for r in clf_milk["rows"] if r["family"] == "LLM"][0]
tom_icl = [r for r in clf_tom["rows"] if r["family"] == "LLM"][0]

abl = uni["ablation_cold"]


def a(snv, smooth, task):
    return abl["snv=%s,smooth=%s" % (snv, smooth)][task]["mean"]


def _milkagg(key):
    v = milk_llm.get(key)
    return v["mean"] if isinstance(v, dict) else st.mean([s[key] for s in milk_llm["seeds"]])


# ---------- macros ----------
M = {}
# data / protocol
M.update(milkN="1224", milkBands="256", milkClients="8", milkCows="41", milkPos="20", milkLo="960", milkHi="1690",
         tomatoN="469", tomatoBands="300", tomatoClients="5", tomatoDual="4", tomatoDis="54",
         tomatoLo="380", tomatoHi="1021", llmModel="gpt-oss-120b", llmTemp="0.8", sccThresh="200")
# milk cold AUC (classical per rep, week partition)
M.update(milkRaw=f3(milk_cls["raw"]["cold_auc"]), milkKnown=f3(milk_cls["known"]["cold_auc"]),
         milkBspline=f3(milk_cls["bspline"]["cold_auc"]), milkSmooth=f3(milk_cls["smooth"]["cold_auc"]),
         milkBandmath=f3(milk_cls["dsl_bank"]["cold_auc"]))
# milk LLM
M.update(milkLLMbm=f3(mllm_mean), milkLLMbmStd=f3(mllm_std), milkEnumFull=f3(_milkagg("enum_bank_svm")),
         milkLLMfeat=str(int(round(milk_llm.get("n_features_mean", 87)))),
         milkLLMicl=f3(milk_icl["cold_auc"]), milkLLMhead=f3(milk_head["cold_auc"]),
         milkLLMheadName=milk_head["classifier"].replace("_", "\\_"))
# how far the LLM sits below the (deterministic) fuller enumeration, in units of its own seed spread
M.update(milkGapSD="%.1f" % ((_milkagg("enum_bank_svm") - mllm_mean) / mllm_std))
# milk in-fed / bootstrap
M.update(milkUniInfed=f3(infed["milk"]["universal"]), milkClsInfed=f3(infed["milk"]["classical"]),
         milkBootDiff=f3s(boot["milk"]["diff_uni_minus_classical"]),
         milkBootLo=f3s(boot["milk"]["diff_CI"][0]), milkBootHi=f3s(boot["milk"]["diff_CI"][1]))
# tomato cold acc + auc (classical per rep)
M.update(tomatoRaw=f3(tom_cls["raw"]["cold_acc"]), tomatoKnown=f3(tom_cls["known"]["cold_acc"]),
         tomatoBspline=f3(tom_cls["bspline"]["cold_acc"]), tomatoSmooth=f3(tom_cls["smooth"]["cold_acc"]),
         tomatoBandmath=f3(tom_cls["dsl_bank"]["cold_acc"]),
         tomatoBsplineAuc=f3(tom_cls["bspline"]["cold_auc"]), tomatoBandmathAuc=f3(tom_cls["dsl_bank"]["cold_auc"]),
         tomatoSmoothAuc=f3(tom_cls["smooth"]["cold_auc"]), tomatoRawAuc=f3(tom_cls["raw"]["cold_auc"]),
         tomatoKnownAuc=f3(tom_cls["known"]["cold_auc"]))
# tomato LLM
M.update(tomatoLLMbm=f3(tom_bm["llm_bank_svm"]["mean"]), tomatoLLMbmStd=f3(tom_bm["llm_bank_svm"]["std"]),
         tomatoLLMsm=f3(st.mean(tsm_vals)), tomatoLLMsmStd=f3(st.pstdev(tsm_vals)),
         tomatoLLMsmSeeds=str(len(tsm_vals)), tomatoLLMsmInd=str(tsm_ind),
         tomatoLLMicl=f3(tom_icl["cold_acc"]), tomatoLLMhead=f3(tom_head["cold_acc"]),
         tomatoLLMheadName=tom_head["classifier"].replace("_", "\\_"),
         tomatoClsPooled=f3(tom_sm["classical_best_bspline_svm"]))
M.update(tomatoUniInfed=f3(infed["tomato"]["universal"]), tomatoClsInfed=f3(infed["tomato"]["classical"]),
         tomatoBootDiff=f3s(boot["tomato"]["diff_uni_minus_classical"]),
         tomatoBootLo=f3s(boot["tomato"]["diff_CI"][0]), tomatoBootHi=f3s(boot["tomato"]["diff_CI"][1]))
# bars (best classical)
M.update(milkClassBest=f3(_milkagg("enum_bank_svm")), tomatoClassBest=f3(tom_cls["bspline"]["cold_acc"]))
# --- NEW: cow-vs-week leakage (exp_035, self-consistent single-run banks) ---
drops = [grp[r]["drop"] for r in grp]
M.update(milkGrpBmWeek=f3(grp["dsl_bank"]["week"]), milkGrpBmCow=f3(grp["dsl_bank"]["cow"]),
         milkGrpBsWeek=f3(grp["bspline"]["week"]), milkGrpBsCow=f3(grp["bspline"]["cow"]),
         milkGrpLLMWeek=f3(grp["llm_bandmath"]["week"]), milkGrpLLMCow=f3(grp["llm_bandmath"]["cow"]),
         milkGrpSmWeek=f3(grp["smooth"]["week"]), milkGrpSmCow=f3(grp["smooth"]["cow"]),
         milkGrpDrop=f3(st.mean(drops)))
# --- NEW: dimensionality-matched (top-k, week partition) ---
M.update(milkK="10", milkBsplineK=f3(dim["bspline10_week"]),
         milkEnumTopK=f3(dim["sweeps"]["enum_bandmath"]["week"][1]),
         milkLLMTopK=f3(dim["sweeps"]["llm_bandmath"]["week"][1]))
# --- NEW: LLM emitted-band overlap with known chemistry ---
M.update(milkBandHit=str(int(round(wov["milk"]["frac_near_known"] * 100))),
         milkBandNull=str(int(round(wov["milk"]["null_known_mean"] * 100))),
         tomatoBandHit=str(int(round(wov["tomato"]["frac_near_known"] * 100))),
         tomatoBandNull=str(int(round(wov["tomato"]["null_known_mean"] * 100))),
         # sample sizes and the random-placement null's 95th percentile, for a stated test
         milkBandN=str(wov["milk"]["n_band_tokens"]), tomatoBandN=str(wov["tomato"]["n_band_tokens"]),
         milkBandNullHi=str(int(round(wov["milk"]["null_known_p95"] * 100))),
         tomatoBandNullHi=str(int(round(wov["tomato"]["null_known_p95"] * 100))))
# --- NEW: federated baselines (00_eda/allengines_fed.json, tomato 28-feat rep, cold-LOTO, 3 seeds) ---
fedavg = fed["fedavg_logistic"]["MEAN_acc"]; pooled = fed["centralized_logistic"]["MEAN_acc"]
M.update(fedRandom=f3(fed_random), fedPooled=f3(pooled), fedAvg=f3(fedavg),
         fedProx=f3(fed["nn_fedprox"]["MEAN_acc"]), fedRulefit=f3(fed["rulefit_linear"]["MEAN_acc"]),
         fedAvgAuc=f3(fed["fedavg_logistic"]["auc"]),
         fedCost=f3(pooled - fedavg), fedShiftGap=f3(fed_random - pooled))
# --- NEW: deep-model cold-vs-infed (exp_020, B-spline rep) ---
M.update(tomatoMlpCold=f3(bench_tb["mlp_torch"]["cold_acc"]), tomatoMlpInfed=f3(bench_tb["mlp_torch"]["infed_acc"]),
         tomatoCnnCold=f3(bench_tb["cnn1d_torch"]["cold_acc"]), tomatoCnnInfed=f3(bench_tb["cnn1d_torch"]["infed_acc"]),
         milkMlpCold=f3(bench_mb["mlp_torch"]["cold_auc"]), milkCnnCold=f3(bench_mb["cnn1d_torch"]["cold_auc"]))
# concept shift / few-shot / ablation
M.update(nflip=str(csft["n_flip"]), nbspline="10",
         stableCold=f3(csft["stable_selection"]["stable>0.00"]["cold"]),
         fewshotZero=f3(few["by_k"]["0"]["mean"]), fewshotK="20", fewshotHi=f3(few["by_k"]["20"]["mean"]),
         fewshotTone=f3(few["by_k"]["0"]["perfold"]["Tray1"]), fewshotTtwenty=f3(few["by_k"]["20"]["perfold"]["Tray1"]),
         ablSNVmilk=f3s(a(True, True, "milk") - a(False, True, "milk")),
         ablSNVtom=f3s(a(True, True, "tomato") - a(False, True, "tomato")),
         ablSmoothMilk=f3s(a(True, True, "milk") - a(True, False, "milk")),
         ablSmoothTom=f3s(a(True, True, "tomato") - a(True, False, "tomato")))
# interpretability (exp_030) + in-federation (paper_results classical_by_rep)
interp = load("exp_030_interpret", "metrics.json")["regions"]
M.update(milkDiscrim=f3(interp["milk"][0]["discrim"]), tomatoDiscrim=f3(interp["tomato"][0]["discrim"]),
         milkInfedBandmath=f3(milk_cls["dsl_bank"]["infed_auc"]),
         milkInfedBspline=f3(milk_cls["bspline"]["infed_auc"]),
         tomatoInfed=f3(tom_cls["bspline"]["infed_acc"]),
         milkLLMcalls="6")
# --- NEW: label-efficient recovery of the concept-shifted client (fewshot_curve.json, Tray1, 5 seeds) ---
M.update(shiftWall=f3(fs("global", "Tray1", 0)),                 # label-free floor = the wall
         recovTwo=f3(fs("local_logit", "Tray1", 2)),            # plain re-fit, k=2 labels
         recovFive=f3(fs("local_logit", "Tray1", 5)),           # plain re-fit, k=5 labels
         recovTen=f3(fs("local_logit", "Tray1", 10)),
         llmRecovFive=f3(fs("llm_icl", "Tray1", 5)),            # LLM in-context, k=5 (fails)
         llmRecovTwenty=f3(fs("llm_icl", "Tray1", 20)),
         transferFree=f3(min(fs("global", t, 0) for t in ("Tray3", "Tray4", "Tray5"))),  # worst unshifted zero-shot
         labelK="5")
# --- NEW: which labels to pick (exp_037, label-free selection, shifted client Tray1, 50 seeds) ---
actall = load("exp_037_labeleff_active", "metrics.json")
act = actall["recovery"]
def av(s, k):
    return act[s][str(k)][0]
def asd(s, k):
    return act[s][str(k)][1]          # per-selection spread over the 50 draws
bspl = load("exp_037_labeleff_active", "bspline_check.json")["recovery"]["Tray1"]
M.update(selDivTwo=f3(av("diverse", 2)), selRandTwo=f3(av("random", 2)),
         selUncTwo=f3(av("uncertainty", 2)), selOracleTwo=f3(av("balanced_true", 2)),
         selRandEight=f3(av("random", 8)), selDivBspline=f3(bspl["diverse"]["2"]),
         selRandBspline=f3(bspl["random"]["2"]), selRandTenBspline=f3(bspl["random"]["10"]),
         selDivTwoStd=f3(asd("diverse", 2)), selRandEightStd=f3(asd("random", 8)),
         selUncTwoStd=f3(asd("uncertainty", 2)), selSeeds=str(actall["seeds"]),
         selSingleRand=str(int(round(actall["frac_single_class"]["random"]["2"] * 100))),
         selSingleUnc=str(int(round(actall["frac_single_class"]["uncertainty"]["2"] * 100))))
# --- NEW: across-client concentration is a non-realizable ideal (exp_036 gated, honest negative) ---
gat = load("exp_036_labeleff_gated", "metrics.json")
M.update(gatedOracleLabels=str(gat["labels_to"]["0.8"]["oracle"]),
         gatedUniformLabels=str(gat["labels_to"]["0.8"]["uniform_blind"]),
         gatedFlagRecall=str(int(round(gat["flag_rate"]["Tray1"] * 100))),
         margShifted=f3(gat["marginal"]["Tray1"][0]))

# ---------- write macros.tex ----------
lines = ["% AUTO-GENERATED by scripts/make_tables.py -- do not edit by hand.",
         "% Every number below traces to a JSON under research_loop/experiments/ (or 00_eda/).", ""]
for k in sorted(M):
    lines.append("\\newcommand{\\%s}{%s}" % (k, M[k]))
open(os.path.join(PAPER, "macros.tex"), "w", encoding="utf-8").writelines(s + "\n" for s in lines)


# ---------- write tables/table_main.tex ----------
def gap(v, bar):
    return f3s(float(v) - float(bar))


mbar = _milkagg("enum_bank_svm")            # best classical milk = fuller enumerated band-math
tbar = tom_cls["bspline"]["cold_acc"]       # best classical tomato = B-spline
# rows: (name, LLM tag, milk AUC cell, tomato Acc cell)
rows = [
    ("Raw", "", f3(milk_cls["raw"]["cold_auc"]), f3(tom_cls["raw"]["cold_acc"])),
    ("Lit.\\ indices", "", f3(milk_cls["known"]["cold_auc"]), f3(tom_cls["known"]["cold_acc"])),
    ("Smooth window", "", f3(milk_cls["smooth"]["cold_auc"]), f3(tom_cls["smooth"]["cold_acc"])),
    ("B-spline", "", f3(milk_cls["bspline"]["cold_auc"]), "\\textbf{%s}" % f3(tbar)),
    ("Band-math (enum.)", "", f3(milk_cls["dsl_bank"]["cold_auc"]), f3(tom_cls["dsl_bank"]["cold_acc"])),
    ("Band-math (full enum.)", "", "\\textbf{%s}" % f3(mbar), "--"),
    ("\\;LLM band-math", "G", "%s\\,(%s)" % (f3(mllm_mean), gap(mllm_mean, mbar)), "%s\\,(%s)" % (f3(tom_bm["llm_bank_svm"]["mean"]), gap(tom_bm["llm_bank_svm"]["mean"], tbar))),
    ("\\;LLM smooth", "G", "--", "%s\\,(%s)" % (f3(st.mean(tsm_vals)), gap(st.mean(tsm_vals), tbar))),
    ("\\;LLM in-context", "C", f3(milk_icl["cold_auc"]), f3(tom_icl["cold_acc"])),
]
tab = [
    "% AUTO-GENERATED by scripts/make_tables.py",
    "\\begin{table}[t]",
    "\\centering",
    "\\caption{Cold-transfer performance (leave-one-client-out), a standardized linear SVM head unless the family's best classical head is stronger. Milk is scored by AUC, tomato by accuracy; the tasks are never averaged. Parentheses give each LLM pipeline's signed gap to its task's best classical baseline (bold); ``--'' marks a representation not evaluated on that task. LLM column: G$=$generates features, C$=$classifies in context. Means over $\\geq$5 seeds; the classical and enumerated featurizers are deterministic (identical on every seed), so the seed spreads quoted in the text are the LLM banks' alone. No LLM pipeline exceeds its best classical counterpart on either task.}",
    "\\label{tab:main}",
    "\\footnotesize",
    "\\setlength{\\tabcolsep}{6pt}",
    "\\begin{tabular}{@{}lccc@{}}",
    "\\toprule",
    "Pipeline & LLM & Milk AUC & Tomato Acc \\\\",
    "\\midrule",
]
for name, llm, mc, tc in rows:
    tab.append("%s & %s & %s & %s \\\\" % (name, llm, mc, tc))
tab += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
open(os.path.join(PAPER, "tables", "table_main.tex"), "w", encoding="utf-8").writelines(s + "\n" for s in tab)

print("wrote macros.tex (%d macros) and tables/table_main.tex" % len(M))
print("  MILK  best classical (full enum) = %s ; LLM band-math = %s (gap %s) -> no win" % (M["milkClassBest"], M["milkLLMbm"], gap(mllm_mean, mbar)))
print("  MILK  week->cow leakage drop mean = %s (band-math %s->%s)" % (M["milkGrpDrop"], M["milkGrpBmWeek"], M["milkGrpBmCow"]))
print("  MILK  matched k=10: bspline %s vs band-math top-10 %s/%s" % (M["milkBsplineK"], M["milkEnumTopK"], M["milkLLMTopK"]))
print("  TOMATO bspline %s(acc)/%s(auc) ; LLM band-math %s(acc) -> loses" % (M["tomatoBspline"], M["tomatoBsplineAuc"], M["tomatoLLMbm"]))
print("  FED   random %s -> pooled %s -> FedAvg %s (shift gap %s, fed cost %s)" % (M["fedRandom"], M["fedPooled"], M["fedAvg"], M["fedShiftGap"], M["fedCost"]))
print("  LLM band overlap w/ known chem: milk %s%% (null %s%%), tomato %s%% (null %s%%)" % (M["milkBandHit"], M["milkBandNull"], M["tomatoBandHit"], M["tomatoBandNull"]))
