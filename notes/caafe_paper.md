# CAAFE — Detailed Notes (paper analysis)

> **Target:** CAAFE paper — "Large Language Models for Automated Data Science: Introducing
> CAAFE for Context-Aware Automated Feature Engineering," Noah Hollmann, Samuel Müller,
> Frank Hutter. arXiv:2305.03403 (NeurIPS 2023 Datasets & Benchmarks / spotlight).
> System (2) of a three-way comparison: LLM-FE (2503.14434), **CAAFE (2305.03403)**, TOMATO (local).

---

## 0. PROVENANCE / IMPORTANT CAVEAT (read first)

The orchestration handed me a target path `undefined/caafe_paper.pdf` and an output dir
`undefined/notes/`. The `undefined` prefix is a **failed path interpolation**: the base variable
never rendered. I verified exhaustively that **no `caafe_paper.pdf` exists anywhere on this
machine** (searched all of `C:\Users\ziyou.tian` incl. Desktop, Downloads, `.claude` caches;
the only local PDFs are two tomato/hyperspectral papers + "Works Cited" in Downloads). The
freshly-created empty `notes/` dir lives at `C:\Users\ziyou.tian\Desktop\Tomato Data FL\notes\`
(created 2026-07-19, same day) — so `undefined` resolves to the TOMATO project root, and this
file is written to `C:\Users\ziyou.tian\Desktop\Tomato Data FL\notes\caafe_paper.md`.

Because the local PDF was never staged, I analyzed the **authoritative public sources** instead:
- **Paper:** arXiv:2305.03403, read via the ar5iv HTML rendering
  (`https://ar5iv.labs.arxiv.org/abs/2305.03403`), which renders the full LaTeX incl. appendices.
- **Official code:** the accompanying repo `github.com/automl/CAAFE`, file `caafe/caafe.py`
  (raw), used to pin down the *exact* prompt string, acceptance-criterion code, and defaults.

Citations below are therefore to **paper section/appendix** and to **repo file:function**, not to
PDF page numbers (there is no local PDF to page-cite). Numbers taken from results *tables* (read
via an HTML-summarizing fetch) are flagged `[table-read — verify vs PDF]`; the abstract-level
headline numbers are verbatim and solid.

---

## 1. METADATA

| Field | Value |
|---|---|
| Title | Large Language Models for Automated Data Science: Introducing CAAFE for Context-Aware Automated Feature Engineering |
| Authors | Noah Hollmann, Samuel Müller, Frank Hutter |
| Affiliations | University of Freiburg; Charité Hospital Berlin (Hollmann); Prior Labs (all three) |
| Venue | arXiv:2305.03403; published NeurIPS 2023 (Datasets & Benchmarks track) |
| Code | `github.com/automl/CAAFE` (also on PyPI as `caafe`) |
| Code license | **CC BY-NC-SA 4.0** — "Free for non-commercial use" (per PyPI project page). Maintainers on PyPI: `noahholl`, `leogri`. |
| Knowledge cutoff of LLMs used | GPT-4 / GPT-3.5, Sept 2021 cutoff (relevant to the leakage-mitigation design) |

**One-line abstract of the method:** an LLM iteratively writes small Python snippets that add (or
drop) one semantically-motivated column at a time to a tabular dataset, each snippet accepted only
if it improves downstream validation performance; the LLM is fed a natural-language **dataset
description** + column stats, and also emits a free-text "Usefulness" rationale per feature
(interpretability).

**Headline result (verbatim from abstract):** "CAAFE improves performance on 11 out of 14 datasets
— boosting mean ROC AUC performance from 0.798 to 0.822 across all dataset — similar to the
improvement achieved by using a random forest instead of logistic regression on our datasets."

---

## 2. DOCUMENT STRUCTURE (section list, in order)

1. Introduction
2. Background
   - 2.1 Large Language Models (LLMs) — "LLMs as Tabular Prediction Models", "LLMs for Data Wrangling"
   - 2.2 Feature Engineering — 2.2.1 Incorporating Semantic Information
3. **Method** — "Prompting LLMs for Feature Engineering Code", "Technical Setup"
4. Experimental Setup — Setup of Downstream-Classifiers; Setup of Automated FE Methods; Evaluating LLMs on Tabular Data; Evaluation Protocol
5. Results
- Appendix A: Acknowledgements
- Appendix B: Broader Impact Statement — B.1 Social Impact of Automation; B.2 Replication of Biases; B.3 AI Model Interpretability; B.4 Risk of increasing AI capabilities
- Appendix C: Reproducibility
- **Appendix D: Full LLM Prompt**
- Appendix E: Additional Results — E.1 Semantic Blinding (**the key ablation**); E.2 Per Dataset Results; E.3 Generated Prompts and Code
- Appendix F: Compute
- Appendix G: Datasets — G.1 Collection & Preprocessing; G.2 Dataset Descriptions

---

## 3. THE CENTRAL CLAIM — "semantic / context-aware AutoML"

The thesis: classical AutoML and classical automated feature engineering (DFS, AutoFeat, OpenFE,
FETCH) are **context-agnostic** — they combine columns by arithmetic without knowing what the
columns *mean*. CAAFE injects **domain knowledge** by giving an LLM the dataset's natural-language
description and column semantics, so the generated features encode "real world knowledge" (feature
combinations/transformations/aggregations that a human data scientist would try). The paper frames
this as extending AutoML to **"semantic AutoML."**

Stated contributions (Introduction, quoted): "i) Reducing the latency from data to trained models;
ii) Reducing the cost of creating ML models; iii) Evaluating a more informed space of solutions
than previously possible with AutoML, but a larger space than previously possible with manual
approaches for integrating domain knowledge; and iv) Enhancing the robustness and reproducibility
of solutions, as computer-generated solutions are more easily reproduced."

Two deliverables per feature: **(a) executable Python code** that creates the column, and **(b) a
natural-language explanation** of why the feature is useful → interpretability is a first-class
output, not an afterthought.

---

## 4. METHOD — the iterative loop

### 4.1 What happens each iteration (Method §3)

- The dataset is split into `D_train` / `D_valid`.
- The LLM is prompted (see §5 for the exact prompt) with: the dataset description, per-column
  dtype + NaN-frequency + sample values, and the required output format.
- The LLM **generates one code block** that adds **exactly one** new column (and may drop columns
  it deems redundant — i.e. feature *selection* is folded into the same step).
- The code block is executed on the current `D_train` and `D_valid`, producing transformed
  `D'_train`, `D'_valid`.
- A downstream classifier is trained on `D'_train` and evaluated on `D'_valid` → performance `P'`.
- **Accept/reject** (see §4.2). If accepted, commit: `D_train := D'_train`, `D_valid := D'_valid`,
  and the kept column persists for later iterations. If rejected, discard the column.
- Repeat for **10 iterations**.

Verbatim (Method): "If P′ exceeds the performance P achieved by training on D_train and evaluating
on D_valid, the feature is kept and we set D_train:=D'_train and D_valid:=D'_valid. Otherwise, the
feature is rejected."

**Error handling / self-repair (verbatim):** "If the execution of a code block raises an error,
this error is passed to the LLM for the next code generation iteration. We observe that using this
technique [CAAFE] recovered from all errors in our experiments." → the traceback becomes part of
the next-round context (a feedback message); this is CAAFE's only "feedback" mechanism.

### 4.2 THE EXACT ACCEPTANCE / REJECTION CRITERION (most important detail)

**Paper wording (Method §3):** performance is measured over **"ten random validation splits"**, and
"the mean change of accuracy and ROC AUC [is] used to determine if the changes of a code block are
kept, i.e. when the average of both is greater than 0."

**Code ground-truth** (`caafe/caafe.py`, `generate_features`):

```python
ss = RepeatedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=0)   # defaults 10, 2
...
improvement_roc = np.nanmean(rocs) - np.nanmean(old_rocs)   # mean ΔROC-AUC over the CV folds
improvement_acc = np.nanmean(accs) - np.nanmean(old_accs)   # mean Δaccuracy over the CV folds
add_feature = True
if improvement_roc + improvement_acc <= 0:
    add_feature = False
```

So the acceptance rule is:

```
accept feature  ⇔  ( mean_folds[ROC_AUC_new − ROC_AUC_old] + mean_folds[ACC_new − ACC_old] ) > 0
```

Key points:
- **Metric = the (unweighted) SUM of two improvements**: mean ROC-AUC gain + mean accuracy gain.
  Equal weighting (1:1). Not ROC-AUC alone; accuracy is co-equal in the decision.
- **Repeated cross-validation**, not a single holdout: `RepeatedKFold(n_splits=10, n_repeats=2,
  random_state=0)` → **20 train/eval fits per candidate feature** in the code default. The paper
  says "ten random validation splits"; the shipped default is 10×2=20. `[paper-vs-code
  discrepancy]`
- `random_state=0` fixed → the split schedule is deterministic across candidates.
- `np.nanmean` → NaN folds (e.g. a metric undefined on a fold) are ignored rather than failing.
- The downstream metric threshold is **strictly > 0** (ties / no-change are rejected).

**Note on the prompt vs the selector:** the prompt text *tells the LLM* "The evaluation metric is
accuracy. The best performing code will be selected." — but the actual code selects on **ROC-AUC +
accuracy**. The LLM is told a simpler story than the real objective. `[notable]`

### 4.3 Downstream classifier inside the loop

- **Paper:** TabPFN is the in-loop evaluator. Verbatim: "We perform ten feature engineering
  iterations and TabPFN (hollmann2022tabpfn) in the iterative evaluation of code blocks" and "The
  features generated by [CAAFE] are chosen with TabPFN as classifier."
- **Code default:** `iterative_method="logistic"` in `generate_features(...)` — i.e. the shipped
  default in-loop evaluator is **logistic regression**, not TabPFN. `[paper-vs-code discrepancy]`
  (TabPFN is TabPFN because it trains/evaluates in ~1 forward pass, making 20 fits/candidate ×
  10 iterations cheap; logistic is the fast fallback in the repo.)
- The same TabPFN pipeline (preprocessing) is used for final evaluation, so the features are
  selected under the model family they will be scored with.

### 4.4 Loop pseudocode (reconstructed from §4.1–4.3)

```
INPUT: D (single table), y target, dataset_description, model=GPT-4, iterations=10
split D → D_train, D_valid
context ← []                      # accumulates prior code blocks + any error tracebacks
for t in 1..iterations:
    prompt ← build_prompt(dataset_description, column_stats(D_train), samples, context)
    code  ← LLM(prompt)           # exactly one added column (+ optional drops); temp=0.5, ≤500 tok, stop="```end"
    try:
        D'_train, D'_valid ← exec_whitelisted(code, D_train, D_valid)
    except Exception as e:
        context.append(error=e)   # feed traceback to next round (self-repair)
        continue
    # RepeatedKFold(10,2) over the data; downstream = TabPFN (paper) / logistic (code default)
    ΔROC ← mean_folds(ROC_new − ROC_old)
    ΔACC ← mean_folds(ACC_new − ACC_old)
    if ΔROC + ΔACC > 0:
        D_train, D_valid ← D'_train, D'_valid   # commit
        context.append(code)                    # kept features visible to later rounds
    else:
        discard code
OUTPUT: transformed dataset + the list of kept code blocks with their "Usefulness" rationales
```

---

## 5. THE FULL PROMPT (verbatim from `caafe/caafe.py`, `get_prompt`)

This is the exact template string sent to the LLM (placeholders in `{...}` are Python f-string
fields: `data_description_unparsed` = the dataset's NL description; `samples` = per-column
lines built by `build_prompt_from_df`; `ds[4][-1]` = the target/label name; `how_many` = a
phrase such as "exactly one useful column and can drop unused columns"):

```text
The dataframe `df` is loaded and in memory. Columns are also named attributes.
Description of the dataset in `df` (column dtypes might be inaccurate):
"{data_description_unparsed}"

Columns in `df` (true feature dtypes listed here, categoricals encoded as int):
{samples}

This code was written by an expert datascientist working to improve predictions. It is a snippet of code that adds new columns to the dataset.
Number of samples (rows) in training dataset: {int(len(df))}

This code generates additional columns that are useful for a downstream classification algorithm (such as XGBoost) predicting "{ds[4][-1]}".
Additional columns add new semantic information, that is they use real world knowledge on the dataset. They can e.g. be feature combinations, transformations, aggregations where the new column is a function of the existing columns.
The scale of columns and offset does not matter. Make sure all used columns exist. Follow the above description of columns closely and consider the datatypes and meanings of classes.
This code also drops columns, if these may be redundant and hurt the predictive performance of the downstream classifier (Feature selection). Dropping columns may help as the chance of overfitting is lower, especially if the dataset is small.
The classifier will be trained on the dataset with the generated columns and evaluated on a holdout set. The evaluation metric is accuracy. The best performing code will be selected.
Added columns can be used in other codeblocks, dropped columns are not available anymore.

Code formatting for each added column:
```python
# (Feature name and description)
# Usefulness: (Description why this adds useful real world knowledge to classify "{ds[4][-1]}" according to dataset description and attributes.)
# Input samples: (Three samples of the columns used in the following code, e.g. '{df.columns[0]}': {list(df.iloc[:3, 0].values)}, '{df.columns[1]}': {list(df.iloc[:3, 1].values)}, ...)
(Some pandas code using {df.columns[0]}', '{df.columns[1]}', ... to add a new column for each row in df)
```end

Code formatting for dropping columns:
```python
# Explanation why the column XX is dropped
df.drop(columns=['XX'], inplace=True)
```end

Each codeblock generates {how_many} and can drop unused columns (Feature selection).
Each codeblock ends with ```end and starts with "```python"
Codeblock:
```

### 5.1 How the per-column stats line is built (`build_prompt_from_df`)

```python
def build_prompt_from_df(ds, df, iterative=1):
    data_description_unparsed = ds[-1]
    ...
    df_ = df.head(10)                       # first 10 rows drive the shown samples
    for i in list(df_):
        nan_freq = "%s" % float("%.2g" % (df[i].isna().mean() * 100))
        s = df_[i].tolist()
        if str(df[i].dtype) == "float64":
            s = [round(sample, 2) for sample in s]
        samples += f"{df_[i].name} ({df[i].dtype}): NaN-freq [{nan_freq}%], Samples {s}\n"
```

So each column is shown to the LLM as, e.g.:
`age (int64): NaN-freq [0.0%], Samples [34, 51, 22, ...]` — i.e. **name, dtype, missing-value %,
and up to-10 sample values** (floats rounded to 2 dp). This is the "column stats + sample values"
context the task asked about.

### 5.2 Required output format demanded of the LLM
- A fenced block starting ```` ```python ```` and ending with `` ```end `` (custom stop token —
  the API call passes `stop=["```end"]`).
- For an **added** column, four scaffolded parts in order: `# (Feature name and description)` →
  `# Usefulness: ...` (the interpretability rationale, tied to the target) → `# Input samples: ...`
  (3 sample values of each input column, forcing the LLM to ground in real data) → the pandas code.
- For a **dropped** column: a one-line explanation comment + `df.drop(columns=['XX'], inplace=True)`.

### 5.3 The "feedback message" after each round
There is **no scored/textual critique** fed back. The only feedback is (a) the accumulating list of
**previously accepted code blocks** (kept features are visible to later rounds and can be reused),
and (b) when a block errors, the **Python error/traceback is inserted into the next prompt** so the
LLM can fix it. Accept/reject itself is silent to the LLM (the model is not told the ROC/ACC delta).

---

## 6. DOWNSTREAM CLASSIFIERS & how CAAFE interacts with them

CAAFE is **classifier-agnostic at deploy time**: features are generated/selected once (using TabPFN
in the loop per the paper) and then the transformed table is handed to *any* downstream classifier.
The paper evaluates the resulting features with five downstream learners:

- **Logistic Regression** (weak linear baseline)
- **Random Forest**
- **TabPFN** (Hollmann et al. 2022 — in-context transformer for small tabular data; also the
  in-loop evaluator)
- **Auto-sklearn 2.0 (ASKL2)** — full AutoML system
- **AutoGluon** — full AutoML system

Preprocessing (shared, from the TabPFN setup): "We impute missing values with the mean, one-hot or
ordinal encoded categorical inputs, normalized features and passed categorical feature indicators,
where necessary, using the setup of hollmann2022tabpfn."

Interaction pattern: CAAFE is a **preprocessing/feature layer** that composes with AutoML rather
than replacing it. Notably, features *selected* with TabPFN still transfer to LR/RF/ASKL2/AutoGluon
and improve them (see per-classifier table §8.2), evidence the gains are not TabPFN-specific.

---

## 7. EXPERIMENTAL SETUP

### 7.1 Datasets (Appendix G)
- **14 datasets total = 10 OpenML + 4 Kaggle.** Small by design.
- Rationale (verbatim): "We focus on small datasets with up to 2,000 samples in total, because
  feature engineering is most important and significant for smaller datasets."
- **OpenML (pre-Sept-2021, possibly in LLM training corpus):** balance-scale, breast-w, cmc,
  credit-g, diabetes, eucalyptus, jungle_chess, pc1, airlines, tic-tac-toe. `[table-read]`
- **Kaggle (post-Sept-2021, "unseen"):** health-insurance, pharyngitis, kidney-stone,
  spaceship-titanic. `[table-read]`
- **Leakage/memorization control (design):** the two-bucket split (old widely-known OpenML vs newer
  lesser-known Kaggle) is deliberately chosen so gains can be checked against the "could-be-
  memorized" boundary. GPT cutoff = Sept 2021.

### 7.2 Automated-FE baselines compared
- **DFS** (Deep Feature Synthesis / featuretools): primitives `add_numeric`, `multiply_numeric`,
  defaults otherwise.
- **AutoFeat:** one feature-engineering step, defaults otherwise.
- **FETCH.**
- **OpenFE.**
- Composition rule: "When combined, CAAFE is applied first and the context-agnostic AutoFE method
  subsequently." → CAAFE stacks *before* a classical AutoFE pass.

### 7.3 Evaluation protocol
- **5 repetitions** per dataset, each a different random seed + different train/test split.
- **50/50 train/test split**, identical splits across all methods ("We split into 50% train and
  50% test samples and all methods used the same splits").
- **10 feature-engineering iterations** per run.
- In-loop selection: RepeatedKFold (paper: "ten random validation splits"; code: 10×2).
- **Headline metric: ROC AUC** (multiclass one-vs-one, "OVO"; the OVO expansion is not spelled out
  in the main text). Accuracy is also tracked and shown in per-example figures.

---

## 8. RESULTS

### 8.1 Headline (verbatim, solid)
- Improves **11 / 14** datasets.
- Mean **ROC AUC 0.798 → 0.822** (with GPT-4, TabPFN downstream). GPT-3.5 → 0.806.
- Magnitude framed as "similar to the improvement achieved by using a random forest instead of
  logistic regression on our datasets" (i.e. a ~0.024 AUC bump ≈ swapping LR→RF).

### 8.2 Per-downstream-classifier mean ROC AUC `[table-read — verify vs PDF]`

| Downstream classifier | No FE | CAAFE (GPT-3.5) | CAAFE (GPT-4) |
|---|---|---|---|
| Logistic Regression | 0.749 | 0.769 | 0.769 |
| Random Forest | 0.782 | 0.790 | 0.803 |
| ASKL2 (auto-sklearn 2) | 0.807 | 0.815 | 0.818 |
| AutoGluon | 0.796 | 0.803 | 0.812 |
| TabPFN | 0.798 | 0.806 | 0.822 |

Takeaway: CAAFE helps **every** downstream family (features transfer beyond the in-loop model),
and **GPT-4 ≥ GPT-3.5** everywhere, biggest GPT-4 edge on RF (0.803 vs 0.790) and TabPFN (0.822 vs
0.806).

### 8.3 vs classical automated-FE methods (TabPFN downstream) `[table-read — verify vs PDF]`

| Method | Mean ROC AUC |
|---|---|
| No Feature Engineering | 0.798 |
| DFS | 0.791 |
| AutoFeat | 0.796 |
| FETCH | 0.798 |
| OpenFE | 0.806 |
| **CAAFE (GPT-4)** | **0.822** |

Classical context-agnostic FE barely moves the needle (some *hurt*: DFS 0.791 < 0.798); CAAFE is the
clear winner — the paper's argument that **semantics, not more arithmetic combinations**, is what
helps on small datasets.

### 8.4 Per-dataset highlights (Appendix E.2) `[table-read — verify vs PDF]`
- **tic-tac-toe**: ~0.699 → ~0.954 (huge; the LLM encodes the game's line/win logic that raw cell
  columns don't expose) — the poster-child example.
- **balance-scale**: ~0.844 → ~0.882.
- **jungle_chess**: ~0.933 → ~0.945.
- **No/negative improvement (the "3 of 14"):** **airlines** (~0.621 → ~0.620) and
  **health-insurance** (~0.575 → ~0.575) essentially flat; a third dataset flat/down.
- A worked single-run figure (tic-tac-toe): "before ROC 0.888, ACC 0.700 → after ROC 0.987,
  ACC 0.980."

---

## 9. THE CONTEXT-AWARENESS ABLATION — "Semantic Blinding" (Appendix E.1)

This is the experiment that directly tests the paper's central claim (that the **dataset
description / semantics** are what drive the gains, not the LLM acting as a generic combinator).

- **Setup:** re-run CAAFE but **conceal the semantics** — "Feature names and the dataset description
  is concealed to CAAFE" (column names replaced with generic tokens; NL description removed). Same
  5 seeds, TabPFN downstream, 14 datasets, ROC AUC.
- **Result (GPT-4):** mean ROC AUC drops **0.822 → 0.800** (−0.022). i.e. removing semantics wipes
  out essentially the *entire* CAAFE gain over the 0.798 no-FE baseline.
- **Result (GPT-3.5):** **0.806 → 0.807** — GPT-3.5 gets ~nothing from semantics (its small gain is
  not semantically driven; consistent with weaker reasoning).
- **Interpretation (paper):** "We find a strong drop in performance from an average AUROC of 0.822
  to 0.8 over all datasets for GPT-4." → the value of CAAFE is **context**, and only a
  strong-enough LLM (GPT-4) converts context into useful features. This is the core evidence for
  "context-aware" in the title.

---

## 10. SAFETY — executing LLM-generated code

The paper explicitly flags the risk of running model-written code and describes its mitigations:

- **Risk (verbatim):** "The automatic execution of AI-generated code carries inherent risks, such
  as misuse by malicious actors or unintended consequences from AI systems operating outside of
  controlled environments."
- **Mitigation — AST whitelist (verbatim):** "We parse the syntax of the generated python code and
  use a whitelist of operations that are allowed for execution. Thus operations such as imports,
  arbitrary function calls and others are excluded." (Implemented in the repo as a `run_llm_code`
  path that walks/validates the AST before `exec`.)
- **Admitted gap (verbatim):** "This does not provide full security, however, e.g. does not exclude
  operations that can lead to infinite loops and excessive resource usage such as loops and list
  comprehensions." → no CPU/time/memory sandbox; a malicious/looping snippet can still hang.
- **Human-in-the-loop:** the authors recommend executing generated code "only after asking the user
  for explicit confirmation that it does not contain dangerous actions or biases."

(Contrast for the synthesis: CAAFE's safety story is an **AST whitelist + user confirmation**, no
process/container isolation — weaker than a true jailed sandbox.)

---

## 11. LIMITATIONS (as acknowledged by the authors)

1. **Depends on a good dataset description** — uninformative/absent descriptions remove the whole
   advantage (this is exactly what Semantic Blinding shows). CAAFE "crucially depends on the users
   inputs."
2. **Bias at three levels** (Appendix B.2): the LLM defines the feature space for a downstream
   model trained on possibly-biased data; "biases of the LLM and the dataset are most likely not
   independent, there is still a risk that the two will be aligned." Worked gender-bias example.
3. **Small-data scope** — validated only on ≤2,000-sample datasets; larger-data behavior untested.
4. **Cost / latency** — GPT-4 ≈ 4:43 min/dataset on their hardware; GPT-3.5 ≈ ¼ the time and ~1/10
   the cost; per-token API cost scales with iterations and shown samples.
5. **Classification-only, single-table** — no regression, no multi-table/relational FE.
6. **LLM reliability** — "LLMs … are not interpretable, or verifiable, and behave less consistently
   than classical ML algorithms … even the best LLMs still fail to count or perform simple
   calculations."
7. **Memorization/leakage risk** — mitigated by the pre/post-cutoff dataset split but not
   eliminated; a known "the LLM may already know this dataset" concern.

---

## 12. CODE MAP (repo `github.com/automl/CAAFE`, file `caafe/caafe.py`)

Paper has no source tree to map; the accompanying code does. Key entry points:

| Symbol | Role |
|---|---|
| `generate_features(ds, df, model="gpt-3.5-turbo", iterative=1, iterative_method="logistic", display_method="markdown", n_splits=10, n_repeats=2, ...)` | Main driver: builds prompt, calls LLM, executes+evaluates each block, accept/reject loop. |
| `build_prompt_from_df(ds, df, iterative=1)` | Assembles the per-column `name (dtype): NaN-freq [x%], Samples [...]` lines (first 10 rows) + pulls the dataset description `ds[-1]`. |
| `get_prompt(...)` | Holds the exact prompt template string reproduced in §5. |
| `run_llm_code(code, df, ...)` | Executes a generated block against `df` under the AST whitelist. |
| `CAAFEClassifier` (sklearn-style wrapper, `caafe/sklearn_wrapper.py`) | `.fit()` runs feature generation then fits a base estimator; `.predict()` applies kept code blocks then the base estimator — the user-facing API. |

Selection internals (verbatim from `generate_features`):
```python
ss = RepeatedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=0)   # 10, 2
improvement_roc = np.nanmean(rocs) - np.nanmean(old_rocs)
improvement_acc = np.nanmean(accs) - np.nanmean(old_accs)
add_feature = True
if improvement_roc + improvement_acc <= 0:
    add_feature = False
```
API call (verbatim): `client.chat.completions.create(model=model, messages=messages,
stop=["```end"], temperature=0.5, max_completion_tokens=500)`.

---

## 13. HYPERPARAMETERS / KNOBS

| Knob | Value | Source |
|---|---|---|
| LLMs | GPT-4 (headline), GPT-3.5-turbo (code default `model=`) | paper + code |
| Sampling temperature | **0.5** | code |
| Max completion tokens | **500** | code |
| Stop token | `` ```end `` | code |
| FE iterations | **10** | paper |
| Features per code block | **exactly 1** added (+ optional drops) | paper + prompt |
| In-loop CV | `RepeatedKFold(n_splits=10, n_repeats=2, random_state=0)` = 20 fits | code (paper says "ten … splits") |
| In-loop downstream | TabPFN (paper) / logistic regression (code default `iterative_method`) | paper vs code |
| Accept rule | `mean_folds(ΔROC) + mean_folds(ΔACC) > 0` | code |
| Repetitions/dataset | 5 seeds, 50/50 train/test | paper |
| Downstream models scored | LogReg, RF, TabPFN, ASKL2, AutoGluon | paper |
| Datasets | 14 (10 OpenML + 4 Kaggle), ≤2000 rows | paper |
| Headline metric | ROC AUC (OVO multiclass) | paper |

---

## 14. NOTABLE DETAILS / DISCREPANCIES (for the synthesizer)

1. **Prompt says "accuracy", selector uses ROC+ACC.** The LLM is told "The evaluation metric is
   accuracy," but candidates are actually accepted on `ΔROC_AUC + Δaccuracy > 0`. The model
   optimizes a proxy that differs from the real objective.
2. **"Ten validation splits" (paper) ≠ RepeatedKFold(10,2)=20 fits (code default).** Minor, but the
   effective in-loop compute is 2× the paper's phrasing.
3. **In-loop evaluator: TabPFN (paper) vs logistic (code default `iterative_method="logistic"`).**
   Anyone reproducing from the repo default will *not* be using TabPFN in the loop unless they pass
   `iterative_method="tabpfn"`.
4. **Accept rule is a strict sum of two deltas, equally weighted** — not ROC-AUC-only despite ROC
   AUC being the headline metric. Ties (Δsum=0) are rejected (conservative — favors fewer features).
5. **Feature *selection* is baked into the same LLM step** (the prompt explicitly invites
   `df.drop(...)`), so CAAFE both adds and prunes columns in one shot.
6. **Interpretability is generated, not post-hoc:** each kept feature ships with its `# Usefulness:`
   rationale — a natural-language audit trail.
7. **Self-repair via error feedback** is claimed to recover from *all* errors in their runs (no
   count given) — a robustness claim worth probing.
8. **Safety = AST whitelist + user confirm**, no resource/time sandbox (loops/list-comps allowed).
9. **License CC BY-NC-SA 4.0** (non-commercial) — relevant if the comparison reuses CAAFE code.
10. **Composition:** CAAFE runs *before* classical AutoFE and *before* AutoML; it is a semantic
    pre-layer, not a competitor to AutoGluon/ASKL2 (it improves them too: +0.011/+0.016 AUC).

---

## 15. RELEVANCE TO THE 3-WAY COMPARISON (LLM-FE / CAAFE / TOMATO)

- **Search style:** CAAFE is **greedy hill-climbing** (accept-if-better, one feature/round, 10
  rounds) with LLM self-repair — *not* an evolutionary/population search. LLM-FE (FunSearch-style)
  maintains a population/program bank; CAAFE keeps only the single running transformed dataset +
  accepted-code list. This is the sharpest algorithmic contrast to note.
- **Acceptance metric:** CAAFE = `ΔROC_AUC + Δaccuracy > 0` over RepeatedKFold(10,2); a concrete,
  citable fitness rule to line up against LLM-FE's and TOMATO's acceptance gates.
- **Context/semantics:** CAAFE's whole thesis (proven by Semantic Blinding: 0.822→0.800 for GPT-4,
  0.806→0.807 for GPT-3.5) is that the **NL dataset description** carries the value — directly
  comparable to TOMATO's use of domain descriptions/SDAAP literature context and to LLM-FE's
  dataset-context prompting.
- **Interpretability:** CAAFE emits a per-feature textual rationale (`# Usefulness:`), aligning with
  TOMATO's "interpretable rules/indices" goal — but CAAFE targets generic tabular data with
  in-distribution 50/50 splits, whereas TOMATO's research emphasis is **cross-client distribution
  shift (cold-LOTO)**, which CAAFE never tests (all CAAFE splits are i.i.d. random).
- **Executor safety:** CAAFE = AST whitelist + human confirm; contrast TOMATO's sandbox "jail" and
  `RowIndependent` featurizer gate — CAAFE has no equivalent leakage-safety invariant, and its
  in-loop CV over all rows is not a cross-client protocol.
- **Downstream model:** CAAFE leans on **TabPFN** (small-data transformer) in the loop; TOMATO uses
  classical models (ELM/SVM/federated aggregators). Both keep "LLM proposes, classical/ICL model
  classifies."

---

## 16. OPEN ITEMS / THINGS TO VERIFY AGAINST THE ACTUAL PDF
- Per-classifier and baseline tables (§8.2–8.4) were read via an HTML-summarizing fetch — confirm
  the exact decimals against the PDF's Tables before quoting in the final synthesis.
- Exact list membership of the "3 of 14 not improved" (airlines + health-insurance confirmed flat;
  identify the third).
- Whether the main text ever pins specific GPT model date-strings (e.g. `gpt-4-0314`) — the code
  default is `gpt-3.5-turbo`; the paper text says only "GPT-4 and GPT-3.5."
- `{how_many}` exact rendered phrase for the 1-feature setting.
```
