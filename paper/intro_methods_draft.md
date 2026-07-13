# Literature-Grounded, Transfer-Safe Feature Selection for Federated, Interpretable Diagnosis of Tomato Disease from VIS/NIR Leaf Spectroscopy

*Draft — Introduction and Methods. Format for submission as 12-pt Times New Roman, double-spaced,
1-inch margins. Citations are author–year (CSE name–year style); see Literature Cited.*

---

## Introduction

### Spectral sensing of plant disease

Plant diseases are a leading cause of crop loss worldwide, and the value of any control measure
depends on detecting infection early, ideally before symptoms are visible to the eye (Sankaran et al.,
2010; Mahlein, 2016). Optical reflectance spectroscopy has become a central tool for this purpose
because it is rapid, non-destructive, and sensitive to the biochemical and structural changes that
accompany stress and infection. In the visible and near-infrared (VIS/NIR) region, reflectance
responds to leaf pigment content, cell structure, and water status, and these responses often shift
during the pre-symptomatic phase of disease (Lowe et al., 2017). Decades of physiological work have
distilled raw reflectance spectra into a compact vocabulary of named vegetation and stress indices:
the normalized difference vegetation index for canopy greenness and vigor (Rouse et al., 1974); the
photochemical reflectance index (PRI), which tracks the xanthophyll photoprotective cycle (Gamon et
al., 1992); narrow-band reflectance ratios diagnostic of stress (Carter, 1994); the plant senescence
reflectance index (Merzlyak et al., 1999); red-edge chlorophyll indices (Gitelson et al., 2003); and
the water band index (Peñuelas et al., 1993). Because each index has a physical interpretation, models
built on them are auditable — an important property when a diagnosis must be trusted and acted upon by
a grower.

### Distributed data and the need for interpretable, federated models

In practice, spectral data accumulate across many growing sites, seasons, instruments, and growers,
and they frequently cannot be pooled into one central dataset because of privacy, proprietary, or
purely logistical constraints. Federated learning was developed to address exactly this situation,
training a shared model from decentralized data without moving the raw records off each participant
(McMahan et al., 2017; Kairouz et al., 2021). Real client data are rarely identically distributed,
however, and heterogeneity-robust optimizers such as FedProx were introduced to stabilize training
under non-independent, non-identically-distributed (non-IID) clients (Li et al., 2020). For
agricultural decision support, a second requirement compounds the first: the resulting model should be
interpretable and trustworthy, which favors rule-based or index-based classifiers over opaque deep
networks whose failures are hard to anticipate.

### Cross-site heterogeneity and the problem of concept shift

The heterogeneity across sites is a form of *dataset shift* (Quiñonero-Candela et al., 2009;
Moreno-Torres et al., 2012). The literature distinguishes *covariate shift*, in which the input
distribution P(x) changes but the input-to-label mapping is stable, from the more damaging *concept
shift*, in which P(y | x) itself changes — the very relationship between spectral features and disease
differs from site to site. Our laboratory's dataset of VIS/NIR spectra from tomato seedling leaves (approximately 380–
1021 nm), partitioned by growing tray, contains an extreme instance of concept shift: on one tray the
reflectance-to-disease mapping is *inverted* relative to the others, so indices that cleanly separate
healthy from diseased leaves on most sites do the opposite on that site. A single global model trained
on the remaining trays therefore collapses when applied to the inverted tray, even though each tray is
internally highly separable. Prior work in the lab established that dense federated models (a neural
network trained with FedProx) reach strong in-distribution accuracy yet fail to transfer to the
inverted site, and that this failure is a property of the shift rather than of any one model class
(Zhou et al., 2025 [verify]). Critically, a concept inversion that leaves P(x) unchanged is invisible
to any detector that inspects only the unlabeled inputs, which places a hard, information-theoretic
limit on how well cross-site generalization can be achieved without labels from the new site.

### Interpretable, literature-grounded reasoning with large language models

Large language models (LLMs) suggest a new route to interpretable diagnosis. When prompted with a
small set of *named* spectral features — rather than the raw spectrum — an LLM can produce
human-readable threshold rules and can reason with few-shot examples and explicit chain-of-thought
(Brown et al., 2020; Wei et al., 2022); recent spectroscopy-specific agents adopt exactly this
"named-feature, never-raw-spectrum" discipline (LUMIR; [author], 2025 [verify]). Discrete,
transferable prompts can be optimized even for black-box, inference-only models to which no gradients
are available (FedDTPT; [author], 2024 [verify]), and retrieval-augmented generation grounds an LLM's
output in an external corpus so that recommendations are traceable to sources rather than to model
memory (Lewis et al., 2020). Domain-specific corpora now make this practical for spectroscopy: the
Spectral Detection and Analysis Paper (SDAAP) dataset pairs thousands of labeled spectroscopy papers
with a retrieval-augmented question-answering pipeline (SDAAP; [author], 2024 [verify]). A gap
nonetheless persists across this body of work. *Which* spectral indices to feed the model is almost
always chosen either by hand or by ranking indices on pooled data — and, as our concept-inversion
result shows, neither literature relevance nor average discriminative power is the same thing as
*transfer-safety* across heterogeneous sites.

### The present study and research question

This study asks whether the feature-selection step itself can be automated and made explicitly
transfer-aware. We introduce a one-time, central-server *bootstrap*: a natural-language description of
the diagnostic need (plant type, data type, and any targeted disease) is passed through a
retrieval-augmented spectroscopy-literature pipeline (SDAAP) that returns candidate detection methods
and spectral indices; each candidate is then computed from the raw spectra, filtered through a
cross-site transfer-safety gate, and templated into chain-of-thought exemplars that are distributed
once to the federated clients. Interpretability is preserved end to end — the clients reason over named
indices and emit threshold rules — and a split-conformal layer supplies calibrated abstention when the
system is confronted with an out-of-distribution site (Vovk et al., 2005; Angelopoulos & Bates, 2023).

**Research Question.** *Can a literature-grounded, retrieval-augmented bootstrap — coupled with a
cross-site transfer-safety gate — automatically select spectral indices that generalize across
heterogeneous field sites for tomato disease detection, matching or exceeding hand-curated features
while preserving interpretability; and what are the limits of such selection when a site's concept
shift cannot be observed at training time?* We test two hypotheses: (H1) literature-proposed,
gate-filtered indices recover in-federation accuracy on the concept-inverted site comparable to a
hand-picked, transfer-safe anchor; and (H2) when the inverted site is held out entirely, no label-free
selection — literature-driven or data-driven — can protect against its inversion, reproducing the
fundamental cold-transfer limit implied by the invisibility of concept shift to input-only detectors.

---

## Methods

### Dataset and preprocessing

The dataset comprises VIS/NIR reflectance spectra of tomato seedling leaves labeled healthy or diseased
(approximately 469 spectra after de-duplication; roughly balanced between classes), each measured over
about 300 spectral bands spanning 380–1021 nm. The tomato seedlings are grown and organized by tray, and
the tray is treated as the natural federated client (so a tray is a set of seedlings, not a single plant). Two data-handling safeguards are applied before any analysis.
First, byte-identical duplicate files are detected by MD5 hash and removed, because one diseased file
was an exact copy of another and would otherwise leak identical samples across the train/test boundary.
Second, sensor saturation at the 16-bit ceiling is clipped to the per-band 99.5th percentile. Because
the recorded values are raw per-tray intensities rather than calibrated reflectance, absolute magnitude
does not transfer across trays; the feature representation (below) is therefore designed to be
scale-invariant.

### Federated partition and evaluation protocols

Each tray constitutes one non-IID client. Two evaluation protocols are used. In the *in-federation*
protocol, every client is split 80/20 (stratified by class); the system may use all clients' training
partitions, and accuracy is measured on each client's held-out test partition, following prior lab
practice. In the *leave-one-tray-out (cold-transfer)* protocol, one entire client is withheld, the
system is trained on the remaining clients, and accuracy is measured on the fully unseen client; this
is the headline test of cross-site generalization and the setting in which concept shift is most
punishing. We report per-client accuracy and the mean across held-out clients, and we break out the
concept-inverted tray specifically. Unless otherwise noted, comparisons in this study use a single
random seed.

### Spectral feature representation

Each spectrum is compressed *locally*, on the client, into a bank of named, physically interpretable
indices; the LLM never receives a raw spectrum, only the small set of rounded named scalars (a
discipline shared with recent spectroscopy LLM agents; LUMIR, [author], 2025 [verify]). Every index is
chosen to be scale-invariant — normalized differences, band ratios, red-edge position, and
continuum-removed band depths — and to be computable within the instrument's 380–1021 nm range, which
excludes the shortwave-infrared water and structural bands used elsewhere in the disease literature.
The index bank is drawn from established indices (Rouse et al., 1974; Gamon et al., 1992; Carter, 1994;
Merzlyak et al., 1999; Peñuelas et al., 1993; Gitelson et al., 2003) and is supplemented by
near-infrared shape features motivated by an empirically observed relative reflectance dip near 930–
950 nm in diseased leaves.

### SDAAP central-server bootstrap

The literature bootstrap runs once, at the central server, before federated training. We vendor the
open SDAAP corpus of 4,461 full-text spectroscopy papers, each labeled by research object,
spectroscopic technique, and chemometric/analysis method (SDAAP; [author], 2024 [verify]). The
pipeline has three stages, reproducing SDAAP's retrieval-augmented method. First, a black-box,
inference-only LLM (Llama-3.1-8B, accessed through an institutional API) extracts structured entities
— research object, spectral technique, and question type — from the natural-language need. Second,
term-frequency–inverse-document-frequency (TF-IDF) cosine similarity retrieves the top-k most relevant
papers by comparing the extracted entities to the paper labels. Third, a second black-box LLM
(gpt-oss-120B) synthesizes recommended detection methods and spectral indices, with source attribution,
from the retrieved labels (Lewis et al., 2020). Because SDAAP's own fine-tuned models are not publicly
released, and because fine-tuning is incompatible with our inference-only constraint, we reproduce
SDAAP's *method* using these black-box models rather than its exact weights. Recommended indices are
mapped to our existing feature bank when they match a known index; when a recommendation supplies a
clean band-arithmetic formula whose wavelengths fall within range, the index is computed fresh from the
raw spectra and added to the feature set; recommendations requiring out-of-range (shortwave-infrared)
wavelengths, or expressing non-elementary formulas, are logged and dropped.

### Transfer-safety gate and chain-of-thought templating

Every candidate index — whether an existing feature or a newly computed one — must pass a cross-client
*transfer-safety gate* before it can guide the clients. For each candidate, we compute its
single-feature area under the ROC curve (AUC) within each training client and take the sign of its
class-direction (whether higher values indicate disease or health). A candidate survives only if its
direction is consistent across all training clients that clear a minimum margin; a candidate whose
direction inverts on any training client is rejected, since such an index cannot be assumed safe on a
novel site. This is the operational mechanism that separates literature relevance from transfer-safety.
For each surviving index, a threshold is set to the median across clients of the midpoint between the
per-client diseased-class and healthy-class medians — a single scalar rather than any raw sample — and
the index, its formula, its threshold, and its class-direction are assembled into a worked
chain-of-thought calculation exemplar (Wei et al., 2022).

### Client rule synthesis and aggregation

The gated exemplars are distributed once to all clients. Using a "show-your-work" prompt, each client
LLM classifies a class-balanced sample of its own leaves — reasoning explicitly over the named indices
it is shown — and emits at most a few threshold rules that may cite only those indices. Candidate rules
are validated (grounded) on each client's own data, and only aggregate scalar statistics leave the
client; a central aggregator LLM then fuses the site rules into a consensus rule set. The final
classifier is this human-readable rule set, evaluated under both protocols above.

### Baselines, ablation, and statistical evaluation

The literature-bootstrapped anchors are compared against three references: a hand-picked,
transfer-safe anchor (PRI) used as a static chain-of-thought exemplar; a federated logistic regression
trained with federated averaging on the full feature representation (McMahan et al., 2017); and a
neural network trained with FedProx as the dense in-distribution ceiling reported in prior lab work
(Li et al., 2020; Zhou et al., 2025 [verify]). The central ablation is an A/B comparison, on identical
clients and splits, between the static hand-picked anchor and the SDAAP-gated anchors, applied to two
LLM rule-synthesis strategies. Primary outcomes are overall and per-client accuracy under the
in-federation and cold-transfer protocols, with the concept-inverted tray reported separately. Finally,
a split-conformal layer is applied to quantify uncertainty: its empirical coverage and abstention rate
serve as a distribution-free detector of the out-of-distribution (concept-inverted) site (Vovk et al.,
2005; Angelopoulos & Bates, 2023).

---

## Literature Cited

*Note to author: entries marked **[verify]** need their exact bibliographic details confirmed before
submission — the lab's prior paper and the three preprints (SDAAP, LUMIR, FedDTPT). Verify volume,
page, and DOI on the remaining entries against the original articles; do not submit unverified
details.*

Angelopoulos, A. N., & Bates, S. (2023). Conformal prediction: A gentle introduction. *Foundations and
Trends in Machine Learning*, 16(4), 494–591.

Brown, T. B., Mann, B., Ryder, N., Subbiah, M., Kaplan, J., Dhariwal, P., … Amodei, D. (2020). Language
models are few-shot learners. *Advances in Neural Information Processing Systems*, 33, 1877–1901.

Carter, G. A. (1994). Ratios of leaf reflectances in narrow wavebands as indicators of plant stress.
*International Journal of Remote Sensing*, 15(3), 697–703.

Gamon, J. A., Peñuelas, J., & Field, C. B. (1992). A narrow-waveband spectral index that tracks diurnal
changes in photosynthetic efficiency. *Remote Sensing of Environment*, 41(1), 35–44.

Gitelson, A. A., Gritz, Y., & Merzlyak, M. N. (2003). Relationships between leaf chlorophyll content and
spectral reflectance and algorithms for non-destructive chlorophyll assessment in higher plant leaves.
*Journal of Plant Physiology*, 160(3), 271–282.

Kairouz, P., McMahan, H. B., Avent, B., Bellet, A., Bennis, M., Bhagoji, A. N., … Zhao, S. (2021).
Advances and open problems in federated learning. *Foundations and Trends in Machine Learning*, 14(1–2),
1–210.

Lewis, P., Perez, E., Piktus, A., Petroni, F., Karpukhin, V., Goyal, N., … Kiela, D. (2020).
Retrieval-augmented generation for knowledge-intensive NLP tasks. *Advances in Neural Information
Processing Systems*, 33, 9459–9474.

Li, T., Sahu, A. K., Zaheer, M., Sanjabi, M., Talwalkar, A., & Smith, V. (2020). Federated optimization
in heterogeneous networks. *Proceedings of Machine Learning and Systems*, 2, 429–450.

Lowe, A., Harrison, N., & French, A. P. (2017). Hyperspectral image analysis techniques for the
detection and classification of the early onset of plant disease and stress. *Plant Methods*, 13, 80.

Mahlein, A.-K. (2016). Plant disease detection by imaging sensors — Parallels and specific demands for
precision agriculture and plant phenotyping. *Plant Disease*, 100(2), 241–251.

McMahan, B., Moore, E., Ramage, D., Hampson, S., & Aguera y Arcas, B. (2017). Communication-efficient
learning of deep networks from decentralized data. *Proceedings of the 20th International Conference on
Artificial Intelligence and Statistics (AISTATS)*, PMLR 54, 1273–1282.

Merzlyak, M. N., Gitelson, A. A., Chivkunova, O. B., & Rakitin, V. Y. (1999). Non-destructive optical
detection of pigment changes during leaf senescence and fruit ripening. *Physiologia Plantarum*, 106(1),
135–141.

Moreno-Torres, J. G., Raeder, T., Alaiz-Rodríguez, R., Chawla, N. V., & Herrera, F. (2012). A unifying
view on dataset shift in classification. *Pattern Recognition*, 45(1), 521–530.

Peñuelas, J., Filella, I., Biel, C., Serrano, L., & Savé, R. (1993). The reflectance at the 950–970 nm
region as an indicator of plant water status. *International Journal of Remote Sensing*, 14(10),
1887–1905.

Quiñonero-Candela, J., Sugiyama, M., Schwaighofer, A., & Lawrence, N. D. (Eds.). (2009). *Dataset Shift
in Machine Learning*. Cambridge, MA: MIT Press.

Rouse, J. W., Haas, R. H., Schell, J. A., & Deering, D. W. (1974). Monitoring vegetation systems in the
Great Plains with ERTS. *Proceedings of the Third ERTS Symposium*, NASA SP-351, 309–317.

Sankaran, S., Mishra, A., Ehsani, R., & Davis, C. (2010). A review of advanced techniques for detecting
plant diseases. *Computers and Electronics in Agriculture*, 72(1), 1–13.

Vovk, V., Gammerman, A., & Shafer, G. (2005). *Algorithmic Learning in a Random World*. New York:
Springer.

Wei, J., Wang, X., Schuurmans, D., Bosma, M., Ichter, B., Xia, F., … Zhou, D. (2022). Chain-of-thought
prompting elicits reasoning in large language models. *Advances in Neural Information Processing
Systems*, 35, 24824–24837.

SDAAP dataset and QA system. (2024). *A quick, trustworthy spectral-detection question-answering system
based on the SDAAP dataset and large language models.* Preprint, arXiv:2408.11557. **[verify authors,
title, venue]**

LUMIR: An LLM-driven unified agent framework for multi-task infrared spectroscopy reasoning. (2025).
Preprint, arXiv:2507.21471. **[verify authors, title]**

FedDTPT: Federated discrete and transferable prompt tuning for black-box large language models. (2024).
Preprint, arXiv. **[verify authors, arXiv identifier]**

Zhou et al. (2025). *[Prior lab study on federated classification of the tomato VIS/NIR spectroscopy
dataset — complete title, authors, and venue.]* **[verify — lab's own publication]**
