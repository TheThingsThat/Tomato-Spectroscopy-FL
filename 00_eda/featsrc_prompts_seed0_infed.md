# Feature-source client prompts (seed 0, round-1 in-fed) — regenerated, 0 API

These are the exact deterministic client inputs (`show_work=True`). The client prompt is identical for `llm_showwork` and `rb_showwork` (they differ only in the AGGREGATOR). Round >=2 prepends a 'Validated insights...' priors block. One example per source below; all sampled prompts are in `featsrc_prompts_seed0_infed.json`.

## source = indices  (leaf 8, tray Tray1, true=diseased, 64 prompts total)

```text
You are an expert plant pathologist analyzing a tomato leaf described ONLY by the named spectral features below (physically meaningful, scale-invariant scalars).

TASK: 1) CLASSIFY as healthy OR diseased. 2) EXPLAIN with threshold rules you applied.
RULES OF EXPLANATION (strict):
- Cite ONLY these features; never invent features/wavelengths: PRI, CTR2, nir_ratio_930_860, NDRE, nir_plateau_norm, WBI, nir_ratio_950_800, red_trough_depth
- Each rule: FEATURE <=|> THRESHOLD -> healthy|diseased . At most 3, prefer simple.

WHAT EACH FEATURE IS (formula : what it measures):
- PRI = (R531-R570)/(R531+R570): photochemical reflectance
- CTR2 = R695/R760: Carter stress index
- nir_ratio_930_860 = R930/R860: NIR dip vs NIR shoulder
- NDRE = (NIR800-RE710)/(NIR800+RE710): red-edge NDVI, chlorophyll
- nir_plateau_norm = mean R[780-900] / mean(spectrum): self-normalized NIR level
- WBI = R900/R970: water band index (in-range)
- nir_ratio_950_800 = R950/R800: deep-NIR vs NIR plateau
- red_trough_depth = continuum-removed depth of the ~670-690 chlorophyll well

WORKED CALCULATION EXAMPLE (illustrative — a different, made-up leaf):
Suppose this leaf's PRI = -0.012. PRI = (R531-R570)/(R531+R570) (photochemical reflectance index) = the normalized difference of reflectance at 531 nm and 570 nm; it tracks the xanthophyll photoprotective response and DROPS toward negative as the plant is stressed. Healthy leaves sit around 0 or slightly positive; stressed leaves fall below about -0.005. So the calculation is: -0.012 < -0.005 (by 0.007), so PRI points toward DISEASED. Written out:
CALCULATION:
- PRI = -0.012 ((R531-R570)/(R531+R570), photochemical reflectance); healthy~>=-0.005; -0.012 < -0.005 => diseased
LABEL: diseased
RULES:
- PRI <= -0.005 -> diseased
WHY: PRI -0.012 is below the ~-0.005 photoprotective-stress threshold.

LEAF FEATURES: PRI=0.00808, CTR2=0.548, nir_ratio_930_860=0.2, NDRE=0.0165, nir_plateau_norm=1.58, WBI=3.36, nir_ratio_950_800=0.12, red_trough_depth=0.765

SHOW YOUR WORK. For EACH feature you rely on, write one CALCULATION line stating its VALUE, its formula, the threshold you compare against, and the arithmetic comparison (e.g. '0.82 > 0.70 => diseased'). Then decide. RESPOND EXACTLY in this order:
CALCULATION:
- <FEATURE> = <value> (<formula>); threshold <T>; <value> <op> <T> => <healthy|diseased>
LABEL: <healthy|diseased>
RULES:
- <FEATURE> <OP> <THRESHOLD> -> <healthy|diseased>
WHY: <one sentence citing only named features>
```

## source = bspline  (leaf 8, tray Tray1, true=diseased, 64 prompts total)

```text
You are an expert plant pathologist analyzing a tomato leaf described ONLY by the named spectral features below (physically meaningful, scale-invariant scalars).

TASK: 1) CLASSIFY as healthy OR diseased. 2) EXPLAIN with threshold rules you applied.
RULES OF EXPLANATION (strict):
- Cite ONLY these features; never invent features/wavelengths: bspline_c0, bspline_c1, bspline_c2, bspline_c3, bspline_c4, bspline_c5, bspline_c6, bspline_c7, bspline_c8, bspline_c9, bspline_c10, bspline_c11
- Each rule: FEATURE <=|> THRESHOLD -> healthy|diseased . At most 3, prefer simple.

WHAT EACH FEATURE IS (formula : what it measures):
- bspline_c0 = weight of shared cubic B-spline basis #0 of 12 over 380-1021 nm (fit to the mean-normalised curve); this basis peaks near 380 nm, so the coefficient tracks the smoothed reflectance level around 380 nm (higher = brighter there)
- bspline_c1 = weight of shared cubic B-spline basis #1 of 12 over 380-1021 nm (fit to the mean-normalised curve); this basis peaks near 413 nm, so the coefficient tracks the smoothed reflectance level around 413 nm (higher = brighter there)
- bspline_c2 = weight of shared cubic B-spline basis #2 of 12 over 380-1021 nm (fit to the mean-normalised curve); this basis peaks near 460 nm, so the coefficient tracks the smoothed reflectance level around 460 nm (higher = brighter there)
- bspline_c3 = weight of shared cubic B-spline basis #3 of 12 over 380-1021 nm (fit to the mean-normalised curve); this basis peaks near 522 nm, so the coefficient tracks the smoothed reflectance level around 522 nm (higher = brighter there)
- bspline_c4 = weight of shared cubic B-spline basis #4 of 12 over 380-1021 nm (fit to the mean-normalised curve); this basis peaks near 595 nm, so the coefficient tracks the smoothed reflectance level around 595 nm (higher = brighter there)
- bspline_c5 = weight of shared cubic B-spline basis #5 of 12 over 380-1021 nm (fit to the mean-normalised curve); this basis peaks near 665 nm, so the coefficient tracks the smoothed reflectance level around 665 nm (higher = brighter there)
- bspline_c6 = weight of shared cubic B-spline basis #6 of 12 over 380-1021 nm (fit to the mean-normalised curve); this basis peaks near 736 nm, so the coefficient tracks the smoothed reflectance level around 736 nm (higher = brighter there)
- bspline_c7 = weight of shared cubic B-spline basis #7 of 12 over 380-1021 nm (fit to the mean-normalised curve); this basis peaks near 807 nm, so the coefficient tracks the smoothed reflectance level around 807 nm (higher = brighter there)
- bspline_c8 = weight of shared cubic B-spline basis #8 of 12 over 380-1021 nm (fit to the mean-normalised curve); this basis peaks near 878 nm, so the coefficient tracks the smoothed reflectance level around 878 nm (higher = brighter there)
- bspline_c9 = weight of shared cubic B-spline basis #9 of 12 over 380-1021 nm (fit to the mean-normalised curve); this basis peaks near 942 nm, so the coefficient tracks the smoothed reflectance level around 942 nm (higher = brighter there)
- bspline_c10 = weight of shared cubic B-spline basis #10 of 12 over 380-1021 nm (fit to the mean-normalised curve); this basis peaks near 989 nm, so the coefficient tracks the smoothed reflectance level around 989 nm (higher = brighter there)
- bspline_c11 = weight of shared cubic B-spline basis #11 of 12 over 380-1021 nm (fit to the mean-normalised curve); this basis peaks near 1021 nm, so the coefficient tracks the smoothed reflectance level around 1021 nm (higher = brighter there)

WORKED CALCULATION EXAMPLE (illustrative — a different, made-up leaf):
Suppose this leaf's bspline_c6 = 1.20. bspline_c6 is the weight of a smooth B-spline basis peaking near 736 nm on the mean-normalised curve, so it tracks the smoothed reflectance level around 736 nm. Healthy leaves tend to hold a higher level across the NIR; a depressed value there can signal stress. Suppose the healthy side here is >= 1.00, then 1.20 >= 1.00 => healthy. Written out:
CALCULATION:
- bspline_c6 = 1.20 (smoothed level near 736 nm, mean-normalised); healthy >= 1.00; 1.20 >= 1.00 => healthy
LABEL: healthy
RULES:
- bspline_c6 >= 1.00 -> healthy
WHY: bspline_c6 1.20 is at/above the ~1.00 level near 736 nm.

LEAF FEATURES: bspline_c0=0.0799, bspline_c1=0.539, bspline_c2=-0.0483, bspline_c3=1.23, bspline_c4=1.8, bspline_c5=-0.296, bspline_c6=2.9, bspline_c7=1.67, bspline_c8=1.51, bspline_c9=-0.34, bspline_c10=0.466, bspline_c11=0.0578

SHOW YOUR WORK. For EACH feature you rely on, write one CALCULATION line stating its VALUE, its formula, the threshold you compare against, and the arithmetic comparison (e.g. '0.82 > 0.70 => diseased'). Then decide. RESPOND EXACTLY in this order:
CALCULATION:
- <FEATURE> = <value> (<formula>); threshold <T>; <value> <op> <T> => <healthy|diseased>
LABEL: <healthy|diseased>
RULES:
- <FEATURE> <OP> <THRESHOLD> -> <healthy|diseased>
WHY: <one sentence citing only named features>
```

## source = both  (leaf 8, tray Tray1, true=diseased, 64 prompts total)

```text
You are an expert plant pathologist analyzing a tomato leaf described ONLY by the named spectral features below (physically meaningful, scale-invariant scalars).

TASK: 1) CLASSIFY as healthy OR diseased. 2) EXPLAIN with threshold rules you applied.
RULES OF EXPLANATION (strict):
- Cite ONLY these features; never invent features/wavelengths: PRI, CTR2, nir_ratio_930_860, NDRE, nir_plateau_norm, WBI, nir_ratio_950_800, red_trough_depth, bspline_c0, bspline_c1, bspline_c2, bspline_c3, bspline_c4, bspline_c5, bspline_c6, bspline_c7, bspline_c8, bspline_c9, bspline_c10, bspline_c11
- Each rule: FEATURE <=|> THRESHOLD -> healthy|diseased . At most 3, prefer simple.

WHAT EACH FEATURE IS (formula : what it measures):
- PRI = (R531-R570)/(R531+R570): photochemical reflectance
- CTR2 = R695/R760: Carter stress index
- nir_ratio_930_860 = R930/R860: NIR dip vs NIR shoulder
- NDRE = (NIR800-RE710)/(NIR800+RE710): red-edge NDVI, chlorophyll
- nir_plateau_norm = mean R[780-900] / mean(spectrum): self-normalized NIR level
- WBI = R900/R970: water band index (in-range)
- nir_ratio_950_800 = R950/R800: deep-NIR vs NIR plateau
- red_trough_depth = continuum-removed depth of the ~670-690 chlorophyll well
- bspline_c0 = weight of shared cubic B-spline basis #0 of 12 over 380-1021 nm (fit to the mean-normalised curve); this basis peaks near 380 nm, so the coefficient tracks the smoothed reflectance level around 380 nm (higher = brighter there)
- bspline_c1 = weight of shared cubic B-spline basis #1 of 12 over 380-1021 nm (fit to the mean-normalised curve); this basis peaks near 413 nm, so the coefficient tracks the smoothed reflectance level around 413 nm (higher = brighter there)
- bspline_c2 = weight of shared cubic B-spline basis #2 of 12 over 380-1021 nm (fit to the mean-normalised curve); this basis peaks near 460 nm, so the coefficient tracks the smoothed reflectance level around 460 nm (higher = brighter there)
- bspline_c3 = weight of shared cubic B-spline basis #3 of 12 over 380-1021 nm (fit to the mean-normalised curve); this basis peaks near 522 nm, so the coefficient tracks the smoothed reflectance level around 522 nm (higher = brighter there)
- bspline_c4 = weight of shared cubic B-spline basis #4 of 12 over 380-1021 nm (fit to the mean-normalised curve); this basis peaks near 595 nm, so the coefficient tracks the smoothed reflectance level around 595 nm (higher = brighter there)
- bspline_c5 = weight of shared cubic B-spline basis #5 of 12 over 380-1021 nm (fit to the mean-normalised curve); this basis peaks near 665 nm, so the coefficient tracks the smoothed reflectance level around 665 nm (higher = brighter there)
- bspline_c6 = weight of shared cubic B-spline basis #6 of 12 over 380-1021 nm (fit to the mean-normalised curve); this basis peaks near 736 nm, so the coefficient tracks the smoothed reflectance level around 736 nm (higher = brighter there)
- bspline_c7 = weight of shared cubic B-spline basis #7 of 12 over 380-1021 nm (fit to the mean-normalised curve); this basis peaks near 807 nm, so the coefficient tracks the smoothed reflectance level around 807 nm (higher = brighter there)
- bspline_c8 = weight of shared cubic B-spline basis #8 of 12 over 380-1021 nm (fit to the mean-normalised curve); this basis peaks near 878 nm, so the coefficient tracks the smoothed reflectance level around 878 nm (higher = brighter there)
- bspline_c9 = weight of shared cubic B-spline basis #9 of 12 over 380-1021 nm (fit to the mean-normalised curve); this basis peaks near 942 nm, so the coefficient tracks the smoothed reflectance level around 942 nm (higher = brighter there)
- bspline_c10 = weight of shared cubic B-spline basis #10 of 12 over 380-1021 nm (fit to the mean-normalised curve); this basis peaks near 989 nm, so the coefficient tracks the smoothed reflectance level around 989 nm (higher = brighter there)
- bspline_c11 = weight of shared cubic B-spline basis #11 of 12 over 380-1021 nm (fit to the mean-normalised curve); this basis peaks near 1021 nm, so the coefficient tracks the smoothed reflectance level around 1021 nm (higher = brighter there)

WORKED CALCULATION EXAMPLE (illustrative — a different, made-up leaf):
Suppose this leaf's PRI = -0.012. PRI = (R531-R570)/(R531+R570) (photochemical reflectance index) = the normalized difference of reflectance at 531 nm and 570 nm; it tracks the xanthophyll photoprotective response and DROPS toward negative as the plant is stressed. Healthy leaves sit around 0 or slightly positive; stressed leaves fall below about -0.005. So the calculation is: -0.012 < -0.005 (by 0.007), so PRI points toward DISEASED. Written out:
CALCULATION:
- PRI = -0.012 ((R531-R570)/(R531+R570), photochemical reflectance); healthy~>=-0.005; -0.012 < -0.005 => diseased
LABEL: diseased
RULES:
- PRI <= -0.005 -> diseased
WHY: PRI -0.012 is below the ~-0.005 photoprotective-stress threshold.

LEAF FEATURES: PRI=0.00808, CTR2=0.548, nir_ratio_930_860=0.2, NDRE=0.0165, nir_plateau_norm=1.58, WBI=3.36, nir_ratio_950_800=0.12, red_trough_depth=0.765, bspline_c0=0.0799, bspline_c1=0.539, bspline_c2=-0.0483, bspline_c3=1.23, bspline_c4=1.8, bspline_c5=-0.296, bspline_c6=2.9, bspline_c7=1.67, bspline_c8=1.51, bspline_c9=-0.34, bspline_c10=0.466, bspline_c11=0.0578

SHOW YOUR WORK. For EACH feature you rely on, write one CALCULATION line stating its VALUE, its formula, the threshold you compare against, and the arithmetic comparison (e.g. '0.82 > 0.70 => diseased'). Then decide. RESPOND EXACTLY in this order:
CALCULATION:
- <FEATURE> = <value> (<formula>); threshold <T>; <value> <op> <T> => <healthy|diseased>
LABEL: <healthy|diseased>
RULES:
- <FEATURE> <OP> <THRESHOLD> -> <healthy|diseased>
WHY: <one sentence citing only named features>
```

