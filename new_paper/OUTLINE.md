# Outline

Target: IEEE MIT URTC 2026. Five pages including references. Two columns, 10 pt, US letter.

## Page budget

One full page of this format holds about 1000 words. The budget below leaves room for one figure
and two tables.

| Part | Words | Notes |
|---|---|---|
| Abstract | 200 | No math. No symbols. Numbers as plain text. |
| I. Introduction | 600 | Related work sits inside this section. |
| II. Data and protocols | 450 | |
| III. Method | 500 | |
| IV. Experimental setup | 350 | |
| V. Results | 700 | Table I, Figure 1 |
| VI. Controls | 600 | Table II. This section carries the paper. |
| VII. Discussion | 250 | Every interpretation in the paper lives here. |
| VIII. Conclusion | 150 | |
| References | about 20 entries | Roughly half a page. |

Prose total is about 3800 words. Cut Section I first if the paper runs long.

---

## Abstract (200 words)

State the locked claim in plain prose. Write every number as text. The IEEE template bans math and
symbols in the abstract.

Order the sentences this way.

1. Bulk tank and individual cow screening for mastitis needs a fast test. Near infrared
   spectroscopy offers one.
2. Feature construction drives accuracy. Standard practice uses fixed preprocessing.
3. This paper tests whether a large language model can propose the features instead.
4. The model reads a task description and a list of absorption bands. It never sees the data.
5. State the result. The bank matches standard preprocessing. It beats B-splines and a hand
   curated index set.
6. State the size. Eighty nine features against two thousand four hundred sixty for brute force
   enumeration.
7. State one control, because the control is the contribution. A deterministic search over the
   same grammar reaches the same accuracy.

Do not write "we". URTC requires third person.

---

## I. Introduction (600 words)

**Paragraph 1. The problem.**
Mastitis costs the dairy industry. Somatic cell count is the reference measure. A laboratory count
is slow and expensive. Near infrared spectroscopy measures a sample in seconds.

**Paragraph 2. The gap.**
A spectrum holds 256 correlated channels. Raw channels classify poorly. Chemometrics solves this
with fixed preprocessing. Scatter correction, derivatives, and smoothing are the standard tools. A
practitioner picks the pipeline by hand and by convention.

**Paragraph 3. The idea under test.**
Recent work uses a large language model to propose features for tabular data. Cite CAAFE and
LLM-FE. Those systems write feature code from a column description. Spectroscopy differs. The
features are band arithmetic, and physics names the bands. A language model has read that physics.

**Paragraph 4. What is missing.**
Prior work reports accuracy. Prior work does not test whether the language model supplies the
value. Three controls settle that question. A deterministic search over the same grammar. A random
draw of bands from the same grammar. An audit of what the prompt supplied.

**Paragraph 5. Contributions.** Write these as a short list.

1. A head to head comparison against 12 classical representations under two federated protocols.
2. A control suite that tests whether the language model does the work.
3. The finding. The bank matches standard preprocessing and does not beat it. The grammar carries
   the value, not the band choices.

**Note on related work.** Five pages does not hold a separate related work section. Fold the
citations into paragraphs 3 and 4. Verify LUMIR and SpectraLLM before citing either. The reference
file marks both as considered and not read.

---

## II. Data and protocols (450 words)

**The data.**
1224 samples. 41 cows. 8 weekly sessions. 256 bands from 960 to 1690 nanometers. Target is somatic
cell count above 200. The positive rate is 0.2026.

**Metric.**
Report area under the ROC curve. Accuracy misleads at this positive rate. An all healthy predictor
scores 0.7984 accuracy and 0.5 area under the curve.

**Two protocols.** Define both, and name the replication unit for each.

| Protocol | Split | Replication unit |
|---|---|---|
| In federation | Per client stratified 70 to 30 | 5 seeds |
| Cold transfer | Leave one week out | 8 week folds |

**Why a client is a week and not a cow.** Write this paragraph close to the protocol table.

> A client is a weekly sampling session. This choice targets temporal and instrument drift, which
> is the shift a deployed screening model meets. The positive rate rises from 0.171 in the first
> session to 0.272 in the last, so the clients are non-identically distributed in the label.
> Grouping by animal instead would make 14 of 41 clients single-class and unable to fit a local
> model. Results therefore describe transfer across sessions within one herd. They do not describe
> transfer to unseen animals.

The last two sentences set the scope of every number in the paper. Keep them.

Two cautions for whoever drafts this.

1. Do not write that week clients avoid subject leakage. Cow clients would not avoid it either. The
   in federation protocol splits 70 to 30 inside each client, so one animal appears in that client's
   train and test under any client definition.
2. The single-class argument rules out one cow per client. It does not rule out cow-binned clients.
   Eight bins of whole cows give zero single-class clients. Do not overstate the argument.

**Warning for the writing.** Never write "5 seeds" for the cold protocol. The folds are fixed and
the reported heads carry no random state. Re-seeding changes nothing. The seed standard deviation
is exactly zero for every deterministic head. The replication unit is 8 folds.

---

## III. Method (500 words)

**The prompt.**
The prompt names the task, the modality, and the physics. The physics block lists the absorption
bands. Fat carbon hydrogen near 1150 and 1210 nanometers. Protein nitrogen hydrogen near 1020 and
1500. Lactose oxygen hydrogen near 1060. Water oxygen hydrogen near 970 and 1450. Free and bound
water near 1412 and 1472. Scatter baseline near 1300.

Print the physics block in the paper. A reader must see what the prompt supplied. Section VI
depends on this.

**Data independence.**
The generator reads no spectra and no labels. It reads the prompt only. This matters for a
federated setting. The bank needs no communication to build.

**The grammar.**
Five operations. Band reflectance. Ratio. Normalized difference. Continuum depth. Curvature. Show
two or three real programs, for example a ratio of a free water and bound water normalized
difference against a curvature near the lactose band.

**Generation and filtering.**
Six calls. Sixteen proposals per call. Ninety six proposals. Remove duplicates. Remove constant
columns. Remove any column that depends on other rows. Eighty nine programs remain.

**Program size.**
Report the measured range. One to six operations. Median four. Mean 3.42. Five programs use a
single operation. Contrast this against 256 dense weights for a preprocessed spectrum.

**Correction to make.** The locked claim says three to seven operations. That figure came from the
other dataset. Use one to six for this paper.

**Reproducibility.**
Report the content hash of the bank. The bank is a fixed artifact.

---

## IV. Experimental setup (350 words)

**Representations.**
Twelve classical representations plus the language model bank. Name them and give the feature
count for each. Raw, B-spline, Gaussian smoothing, smoothing, scatter correction, first and second
derivatives, continuum removal, wavelet, a hand curated index set, a rich grammar bank, and brute
force pairwise enumeration.

**Classifiers.**
A roster of 23 heads. Report the best head per representation. Report only heads that carry no
random state, so a reader can reproduce the number exactly.

**Justify the best head convention.** Nested selection on training folds gives an optimism of
exactly zero for the language model bank and for smoothing, scatter correction, and Gaussian
smoothing. The convention does not inflate the result. Give this one sentence and a number.

**Statistics.**
Pair every comparison on the fold or the seed. Use the correct t multiplier for the sample size.
Report a confidence interval, not only a p value. Correct for multiple comparisons across the 12
contrasts. Use an equivalence test for any claim of similarity.

**Equivalence.**
A non significant difference does not show equivalence. State the margin before looking at the
result. At eight folds the smallest supportable margin is about 0.05 area under the curve.

---

## V. Results (700 words)

**Table I. The leaderboard.**
Every representation. Both protocols. Best deterministic head, area under the curve, and feature
count. Order by cold transfer score. Mark the language model bank.

Cold transfer, top of the table: brute force 0.7865 at 2460 features, rich grammar bank 0.7799 at
576, scatter correction 0.7724 at 256, smoothing 0.7715 at 31, the language model bank 0.7671 at
89. In federation: brute force 0.7667, rich grammar bank 0.7577, the language model bank 0.7498 at
89, first derivative 0.7438, smoothing 0.7400.

**Figure 1. Paired differences.**
A forest plot. Four contrasts. The language model bank against B-splines and against the hand
curated set, under both protocols. Plot the point estimate and the 95 percent interval. Draw the
zero line. The in federation B-spline interval crosses zero. Show that rather than hide it.

**Report numbers only in this section. Move every reading of those numbers to Section VII.**

**Paragraph 1. Contrasts that reach significance.**
Against B-splines under cold transfer, plus 0.0471, interval 0.0205 to 0.0737, p equals 0.0041,
seven of eight folds. Against the hand curated set under cold transfer, plus 0.0775, interval
0.0325 to 0.1226, p equals 0.0048, eight of eight folds. Against the hand curated set in
federation, plus 0.0868, interval 0.0581 to 0.1154, p equals 0.0011, five of five seeds. All three
survive Holm correction across the twelve contrasts.

**Paragraph 2. Contrasts that do not reach significance.**
Against B-splines in federation, plus 0.0539, interval minus 0.0025 to plus 0.1102, p equals
0.0569, five of five seeds. Against smoothing, scatter correction, and the first derivative, every
difference falls inside plus or minus 0.022 on both protocols. Report each equivalence test and the
pre-registered margin.

**Paragraph 3. Contrasts where the bank scores lower.**
The rich grammar bank and brute force enumeration score higher on both protocols. The gaps under
cold transfer are 0.0128 and 0.0194. Report the interval for each.

**Paragraph 4. Design sensitivity.**
State the minimum detectable effect. At eight folds it is 0.024 to 0.063 area under the curve. At
five seeds the signed rank test cannot return a value below 0.0625.

---

## VI. Controls. Does the language model supply the value? (600 words)

This section is the contribution. No prior work in this area reports these controls.

**Table II. The control suite.** One row per control. Columns for what it tests, the number, and
the reading.

**Control 1. Deterministic search over the same grammar.**
Enumerate the grammar over the same bands. No language model. Cold transfer 0.7965 against 0.7505.
In federation 0.7491 against 0.7498, which is a tie. Reading: the language model is a cheap route
to a compact bank. It is not necessary for the accuracy.

**Control 2. Random bands inside the same grammar.**
Draw 89 programs at random from the grammar. Repeat 200 times. The published bank sits at the 49.5
percentile, p equals 0.51. Reading: the grammar carries the value. The band choices do not.

**Control 3. What the prompt supplied.**
62 percent of the emitted band slots fall within 15 nanometers of a band printed in the prompt.
Reading: the physical grounding is largely supplied, not recalled.

**Control 4. Generation variance.**
Twelve independent generation runs. Standard deviation 0.0110 in federation. The published bank is
the worst of the twelve. Reading: the reported number understates the method. Report the spread
next to the point estimate.

**Control 5. Subject structure.**
Every held out row belongs to a cow that appears in training. A predictor that uses each cow's past
positive rate, and no spectra at all, reaches 0.8750 in federation.

Give control 5 its own short paragraph and make the defense. That predictor needs a laboratory
count for each animal. Near infrared spectroscopy exists to replace that count. The control
measures subject structure. It is not a deployable competitor.

Report each control as a number in this section. Move the reading of the control set to
Section VII.

---

## VII. Discussion (250 words)

Every interpretation in the paper lives here. Sections V and VI report numbers. This section says
what they mean.

**Paragraph 1. What the accuracy results mean.**
The bank matches standard preprocessing and does not beat it. It beats B-splines and the hand
curated set. The B-spline result reaches significance under cold transfer and not in federation,
where the effect is large and one sided but five seeds cannot resolve it. Say indistinguishable
within the stated margin, never equal.

**Paragraph 2. What the controls mean.**
A deterministic search over the same grammar reaches the same accuracy. Random bands inside that
grammar do as well as the chosen bands. Most emitted bands appear in the prompt. Read together,
these place the value in the grammar and in the prompt, not in the model's choice of bands.

**Paragraph 3. What the method is good for.**
The language model gives a fast route to a compact and readable feature bank. It needs no data
access, so it costs no communication in a federated setting. That is the practical case for it, and
it does not rest on beating standard preprocessing.

---

## VIII. Conclusion (150 words)

Restate the finding in two sentences. Name the one thing a practitioner should take away. A
language model gives a fast route to a compact and readable feature bank for near infrared data.
The bank matches standard preprocessing and does not beat it. A deterministic search reaches the
same place.

Name the next experiment. A second generating model, and a cow disjoint split.

---

## Figures and tables

| Item | Placement | Source |
|---|---|---|
| Table I. Leaderboard | Section V, two column width | `00_eda/meta_top10.json` |
| Figure 1. Paired differences | Section V, single column | Computed from per fold values |
| Table II. Control suite | Section VI, single or two column | The five controls |

Number figures with Arabic numerals. Number tables with Roman numerals.

## Open items before drafting

1. Run 15 to 20 in federation seeds. This decides whether the B-spline claim holds on both
   protocols or on one.
2. Pick the equivalence margin and run the test.
3. Re-verify the B-spline and hand curated rows against the current library stack.
4. Check LUMIR and SpectraLLM before citing either.
