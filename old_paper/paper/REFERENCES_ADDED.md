# REFERENCES_ADDED.md

References **not** in the project bank (`paper/literature_cited.md`) that were added because the paper's
methods use them. Each was verified via web search (2026-07); real venue + DOI only, no guessed details.
Kept separate from `refs_provided.bib` (the triaged bank) in `refs_added.bib` for review.

| key | full citation | DOI / link | cited at | why needed |
|---|---|---|---|---|
| `rodriguez2025mastitis` | P. Rodríguez-Hernández, N. Núñez-Sánchez, S. Molina-Gay, V. Rodríguez-Estévez, F. Cardoso-Toset, "Near infrared spectroscopy analysis as a screening tool to classify milk from bovine subclinical mastitis and promote pathogen-based therapy," *Applied Food Research*, vol. 5, no. 1, art. 100651, 2025. | [10.1016/j.afres.2024.100651](https://doi.org/10.1016/j.afres.2024.100651) | Intro (livestock disease detection); Methods (milk near-null regime) | Added after the citation audit flagged that "livestock" detection and the "no direct somatic-cell band" claim were uncited; a real milk-NIR mastitis-screening study. Verified via Crossref. |
| `diazolivares2023milk` | J. A. Diaz-Olivares, A. van Nuenen, M. J. Gote, V. Fonseca Díaz, W. Saeys, I. Adriaens, B. Aernouts, "Near-infrared spectra dataset of milk composition in transmittance mode," *Data in Brief*, vol. 51, art. 109767, 2023. | [10.1016/j.dib.2023.109767](https://doi.org/10.1016/j.dib.2023.109767) | Methods (Data) | The public milk NIR transmittance dataset used for the mastitis task; requested by the authors. |
| `barnes1989snv` | R. J. Barnes, M. S. Dhanoa, S. J. Lister, "Standard normal variate transformation and de-trending of near-infrared diffuse reflectance spectra," *Appl. Spectrosc.*, vol. 43, no. 5, pp. 772–777, 1989. | [10.1366/0003702894202201](https://doi.org/10.1366/0003702894202201) | Methods (preprocessing); universal model | SNV is the scatter-correction step in the universal recipe and preprocessing sweep; originating reference. |
| `barker2003plsda` | M. Barker, W. Rayens, "Partial least squares for discrimination," *J. Chemometrics*, vol. 17, no. 3, pp. 166–173, 2003. | [10.1002/cem.785](https://doi.org/10.1002/cem.785) | Methods (models); universal model | PLS-DA is the latent-linear head used throughout the benchmark and the universal model. |
| `mcnemar1947` | Q. McNemar, "Note on the sampling error of the difference between correlated proportions or percentages," *Psychometrika*, vol. 12, no. 2, pp. 153–157, 1947. | [10.1007/BF02295996](https://doi.org/10.1007/BF02295996) | Methods (evaluation); Results | Per-sample McNemar test is the primary significance test (the cold protocol has too few folds for a fold-level test). |
| `pedregosa2011sklearn` | F. Pedregosa *et al.*, "Scikit-learn: Machine learning in Python," *J. Mach. Learn. Res.*, vol. 12, pp. 2825–2830, 2011. | [JMLR](https://www.jmlr.org/papers/v12/pedregosa11a.html) | Methods (implementation) | All classical models/heads are scikit-learn implementations. |

## Note on prior lab work (`zhou2025priorlab`, from the bank as [34])
The bank flags this entry's authors/title/venue as unverified ("[verify — complete title, authors, and venue
with the lab's actual publication]"). Per the no-guessing rule it is included as a `% TODO:` placeholder in
`refs_provided.bib` and must be completed with the lab's actual publication details before submission.
Bank entry [35] (Debnath, course project) is explicitly "not a public citation" and is excluded.
