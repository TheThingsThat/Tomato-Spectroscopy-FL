# FORMATTING_NOTES.md

How the paper follows the two guides, and every place a judgment call or conflict was resolved.

## Revision 3 (URTC 2025 compliance)
Checked against the two URTC documents now in `Examples and instructions/`:
`paper_submission_2025.pdf` (IEEE MIT URTC 2025 guidelines) and `conference-template-letter.docx` (the IEEE
conference template). Compliant: $\leq 5$ pages, single-spaced, 10 pt, two-column, US-letter; named authors
(the template shows author blocks, so the submission is not anonymous); abstract 200 words ($\leq 500$);
figures Arabic / tables Roman; reference titles render in sentence case; "et al." only for $\geq 6$ authors.
Fixes applied for compliance:
- **No math/symbols in the abstract** (template's CRITICAL rule): the four AUC/accuracy numbers were moved
  out of math mode to plain text.
- **Third-person body** (URTC 9(d)): all 16 first-person "we/our" were converted to third person
  ("this work/this paper", or passive).
- **Abbreviations defined at first use** (AUC, SVM, PLS-DA, LDA, MLP, 1-D CNN), in addition to LLM, VIS/NIR,
  LW-NIR, SNV that were already defined.
- Flagged to the author (not auto-changed): author eligibility (URTC asks each author to be an undergrad or a
  high-school student on a university project); "Index Terms" vs. the template's "Keywords"; abbreviations in
  the title/heads (LLM, VIS/NIR) which are the recognized core terms.

## Revision 2 (author-requested changes)
- **Fonts.** Added `newtxtext`+`newtxmath` (real Times). This (a) removes the `TU/ptm` substitution warnings
  under XeTeX and (b) makes `\textbf` render properly in the title and abstract (the CM fallback was dropping
  bold shapes). The title is now bold; the abstract body is bold; IEEEtran renders the "Abstract" and
  "Index Terms" leads bold-italic.
- **Authors.** Four authors added (Tian; Debnath; Taskin; Reisi Gahrooei) via `\IEEEauthorblockN/A`.
- **Content.** The "single cross-task / universal model" thread was removed throughout (abstract, intro
  contribution, methods, results subsection, discussion, conclusion, and the Table I row). Sections were
  expanded (LLM-prompting detail, model roster, an interpretability paragraph, in-federation results, and a
  Limitations paragraph) to keep the body at a full five pages. "leaf"$\to$"seedling"; milk data source cited
  (`diazolivares2023milk`); tomato noted as an internal UF dataset; "yes/no"$\to$"yes or no"; named
  feature-combination "+"/"$\oplus$" changed to "\&".

## Document class
- **No template `.tex` was provided** in `Examples and instructions/` — only the Purdue-OWL *IEEE General
  Format* guide (PDF) and the project `research_paper_structural_blueprint.md`. Per the instruction to match
  the template the guides use, and since none exists, the standard **`\documentclass[conference]{IEEEtran}`**
  is used. It implements every convention the OWL guide lists:
  | OWL guide requirement | IEEEtran conference provides |
  |---|---|
  | title centered, 24 pt | `\title`+`\maketitle` |
  | byline 10 pt, separate lines | `\IEEEauthorblockN` / `\IEEEauthorblockA` |
  | body 10 pt, two columns, equal last-page columns | class default (`\balance` not needed at 5 pp) |
  | abstract + index terms first | `abstract` env + `IEEEkeywords` |
  | primary headings: Roman numeral, small caps, centered | `\section` |
  | secondary headings: capital letter, italic, title case, left | `\subsection` |
  | drop cap two lines + small caps lead | `\IEEEPARstart` |
  | figures/tables/eqns numbered separately, centered | class default |
  | References formatted like a primary heading, unnumbered | `\bibliographystyle{IEEEtran}` |

## Conflicts between the two guides
- The project blueprint's reference paper is a *single-framework federated* study; ours is a *comparative
  representation* study. **Where the blueprint's section-by-section beats assume one framework, we keep the
  blueprint's pacing and transition devices but adapt the "two evaluation pipelines" split to our two
  protocols (cold-transfer, in-federation) and two tasks.** This is the only structural adaptation; the
  blueprint wins on all wording/pacing conventions. No direct contradiction with the OWL guide was hit.
- The OWL guide asks for a drop cap + 8–12 small-caps lead characters; `\IEEEPARstart` does exactly this and
  is used at the start of Section I.

## Assumptions
- **References count toward the 5-page limit.** The OWL guide does not state otherwise; per the assignment,
  when the guide is silent we assume references count, and the paper is fit to $\leq 5$ pages including them.
- **Metric convention:** milk mastitis is reported by AUC, tomato by accuracy; the two are never averaged
  (different modality, balance, and clinical meaning). Stated once in the Data section and in every table.
- **Std convention:** all performance numbers are mean over $\geq 5$ seeds; cold-transfer with full training
  folds and deterministic latent-linear solvers is seed-invariant (std $\approx 0$) and reported as such.
  The two LLM headlines are firmed to 10 seeds.

## Float and number discipline
- 5 floats (Fig. 1–4, Table I), within the 5–6 requested. Data-efficiency (learning curve) is reported in
  text, not as a float, and no cost–accuracy float is drawn because only LLM call counts were logged.
- No number is typed into prose: every value is a macro from `macros.tex`, written by
  `scripts/make_tables.py` from `research_loop/experiments/**/metrics.json`. The one results table is a
  generated `\input` fragment (`tables/table_main.tex`). Re-running `make` updates every number.
