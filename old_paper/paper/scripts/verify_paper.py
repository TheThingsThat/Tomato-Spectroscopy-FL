"""verify_paper.py — integrity checks for the paper build.
(1) every macro referenced in prose is defined in macros.tex;
(2) every \cite key resolves to an entry in the .bib files;
(3) the compiled main.log has no undefined references/citations (font warnings ignored);
(4) spot-check a few headline macros against their source metrics.json.
Run: .venv-nvflare/Scripts/python.exe paper/scripts/verify_paper.py
"""
import glob
import json
import os
import re

P = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))       # paper/
EXP = os.path.join(P, "..", "research_loop", "experiments")
ok = True


def rd(p):
    return open(p, encoding="utf-8", errors="ignore").read()


# (1) macros
defined = set(re.findall(r"newcommand\{\\([A-Za-z]+)\}", rd(os.path.join(P, "macros.tex"))))
sec_text = "".join(rd(f) for f in glob.glob(os.path.join(P, "sections", "*.tex")))
# macro-like tokens that share our naming families
suspect = set(re.findall(r"\\((?:milk|tomato|abl|few|stable|nflip|nbspline|uni)[A-Za-z]*)", sec_text))
missing = sorted(t for t in suspect if t not in defined)
print("[1] macros defined=%d; prose macro-like tokens=%d; UNDEFINED=%s"
      % (len(defined), len(suspect), missing or "none"))
ok = ok and not missing

# (2) citations
bibkeys = set()
for b in ("refs_provided.bib", "refs_added.bib"):
    bibkeys |= set(re.findall(r"@\w+\{([^,]+),", rd(os.path.join(P, b))))
cited = set()
for f in glob.glob(os.path.join(P, "sections", "*.tex")) + [os.path.join(P, "main.tex")]:
    for grp in re.findall(r"\\cite\{([^}]+)\}", rd(f)):
        cited |= {c.strip() for c in grp.split(",")}
miss_c = sorted(cited - bibkeys)
print("[2] bib keys=%d; cited=%d; CITED-missing-from-bib=%s" % (len(bibkeys), len(cited), miss_c or "none"))
print("    (uncited bib entries, harmless): %s" % sorted(bibkeys - cited))
ok = ok and not miss_c

# (3) log
logp = os.path.join(P, "main.log")
if os.path.exists(logp):
    und = [l.strip() for l in rd(logp).splitlines()
           if "undefined" in l.lower() and "font" not in l.lower()]
    print("[3] main.log undefined (non-font) lines=%d %s" % (len(und), und[:3]))
    ok = ok and not und
else:
    print("[3] main.log not found (compile first)")

# (4) spot-check headline macros vs source JSON
def jload(*a):
    return json.load(open(os.path.join(EXP, *a)))


def f3(x):
    return "%.3f" % float(x)


checks = []
tbm = jload("paper", "tomato_bandmath_5seed.json")["llm_bank_svm"]["mean"]
checks.append(("tomatoLLMbm", f3(tbm)))
pr = jload("paper", "paper_results.json")["tasks"]
checks.append(("tomatoBspline", f3(pr["tomato"]["classical_by_rep"]["bspline"]["cold_acc"])))
checks.append(("milkBandmath", f3(pr["milk"]["classical_by_rep"]["dsl_bank"]["cold_auc"])))
# headline numbers for the pivoted paper: federation-is-free, milk cow-leakage drop, full-enum baseline
fedj = json.load(open(os.path.join(P, "..", "00_eda", "allengines_fed.json")))["cells"]
checks.append(("fedAvg", f3(fedj["fedavg_logistic"]["MEAN_acc"])))
grpj = jload("exp_035_milk_grouping", "metrics.json")["reps"]
import statistics as _st
checks.append(("milkGrpDrop", f3(_st.mean([grpj[r]["drop"] for r in grpj]))))
mac = rd(os.path.join(P, "macros.tex"))
print("[4] spot-check macros vs source JSON:")
for name, want in checks:
    m = re.search(r"newcommand\{\\%s\}\{([^}]*)\}" % name, mac)
    got = m.group(1) if m else "MISSING"
    status = "OK" if got == want else "MISMATCH"
    ok = ok and status == "OK"
    print("    \\%-16s macros=%s  source=%s  %s" % (name, got, want, status))

print("\nRESULT:", "ALL CHECKS PASS" if ok else "*** FAILURES ABOVE ***")
