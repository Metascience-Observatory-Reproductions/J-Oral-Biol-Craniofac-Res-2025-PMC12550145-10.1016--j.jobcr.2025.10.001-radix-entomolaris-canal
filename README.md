# Reproducing data in "Morphotype stratification of radix entomolaris in mandibular molars" with a random number generator

## Summary

- All **120 cells** of the paper's Table 6 (20 rows, 6 columns) are reproduced by one short
  NumPy program seeded with `np.random.seed(42)`.
- The three measurement columns are `np.random.normal` draws (means 27, 25 and 0.63; SDs 3, 2.5
  and 0.04) and "Fusion Status" is `np.random.randint(0, 2, 20)`, drawn in that order from one
  stream. "Bifurcation Present" equals the rule curvature > 28 and volume > 24, and "Morphotype"
  equals a 2-means clustering of the standardised volume and roundness columns.
- The table is captioned "Root canal metrics and morphotype labels for machine learning
  analysis." The Methods describe 100 extracted molars scanned by micro-CT. The paper does not
  say that any values were simulated.
- The decision tree in Fig. 8 (20 samples, splits at curvature 28.216 and 30.436) and the ROC
  curve in Fig. 7 (AUC 0.77) are computed from these 20 rows.

## Paper

Dev S. S., Ramadoss R., Nitya K., Sundar S., Panneer Selvam S., Hema Shree K. "Morphotype
stratification of radix entomolaris in mandibular molars." *Journal of Oral Biology and
Craniofacial Research* 2025; 15(6): 1681–1689.
[doi:10.1016/j.jobcr.2025.10.001](https://doi.org/10.1016/j.jobcr.2025.10.001) ·
[Europe PMC](https://europepmc.org/article/PMC/PMC12550145).

## Important

Findings discussed in this README file are presented for informational purposes only. Nothing shown or expressed is intended to be an accusation of misconduct against any party, nor should be used in place of an independent investigation by responsible authorities. We believe the material included here is accurate; however, this material has not been independently verified, audited, or tested. We cannot and do not guarantee that it is error-free. Everything here is based on publicly available information, which may be incomplete or in error. Additional information, such as raw data or clarification by the authors, could affect the information presented and any concerns expressed. So far as we know, none of the authors involved in the production of this material have any financial conflicts of interest with the research or researchers discussed.

## Table 6

Table 6 is captioned "Root canal metrics and morphotype labels for machine learning analysis."
It has 20 rows and the six columns shown below. `table6.csv` is the table as printed, with a row
number added. (The article prints the second header as "mmÂ³".)

What the paper says about the data:
- Methods, Section 2.1: "A total of 100 extracted mandibular first molars exhibiting a confirmed
  three-rooted Radix Entomolaris (RE) configuration were selected from a curated academic
  endodontics repository."
- Section 2.4: "Other measured parameters included canal curvature (using Schneider's method),
  root length (CEJ to apex), volumetric canal size (in mm3), and the number of canal orifices".
  Root fusion "was assessed in axial and coronal views and coded as a binary variable".
- Section 2.5: "Visualization of clustering results and classifier rules was performed using
  Seaborn and Matplotlib libraries in Python".
- Section 3.6 introduces Table 6: "These findings underscore the potential utility of combining
  quantitative imaging metrics with machine learning to enhance diagnostic accuracy and
  preoperative planning in endodontics (Table 6, Fig. 9)."
- The same section says the ROC analysis "was (hypothetically) conducted using volumetric canal
  size as a predictor for canal bifurcation". This qualifier, the only one in the article, is
  attached to the ROC analysis, not to Table 6.
- The article has no data availability statement and no supplementary material.

## Finding

The whole table follows from this program (Python, the language Section 2.5 names):

```python
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

np.random.seed(42)
curvature = np.random.normal(27, 3, 20)        # Canal Curvature (°)
volume    = np.random.normal(25, 2.5, 20)      # Volumetric Canal Size (mm3)
roundness = np.random.normal(0.63, 0.04, 20)   # Root Roundness Index
fusion    = np.random.randint(0, 2, 20)        # Fusion Status (Binary)
bifurcation = ((curvature > 28) & (volume > 24)).astype(int)
X = StandardScaler().fit_transform(np.column_stack([volume, roundness]))
cluster = KMeans(n_clusters=2, random_state=42, n_init=10).fit_predict(X)
# Morphotype: the cluster with the higher mean roundness is printed "Simple"
```

- **Measurements, 60 of 60 cells.** Curvature, volume and roundness are normal draws with means
  27, 25 and 0.63 and SDs 3, 2.5 and 0.04. They are printed rounded to 5, 5 and 6 decimals, with
  trailing zeros dropped.
- **Fusion Status, 20 of 20 cells.** `randint(0, 2, 20)`, drawn straight after the 60 normals.
- **Bifurcation Present, 20 of 20 cells.** It is not drawn. It is 1 exactly when curvature > 28
  and volume > 24. These are the cut-offs Section 3.6 reports: "Key decision splits included
  canal curvature greater than 28° and canal volume exceeding 24 mm3". The rule gives the same
  result on the rounded and unrounded values.
- **Morphotype, 20 of 20 cells.** The five "Simple" rows (1, 8, 12, 15, 20) are the
  minimum-inertia two-cluster split of standardised (volume, roundness). `replay.py` finds that
  split without scikit-learn by trying every split of the 20 rows; `checks.py` confirms that
  scikit-learn's `KMeans` agrees. No other combination of the table's columns gives this split.
- **Stream positions.** One stream in column order: normal draws 0–59, then the 20 integers.
- The paper does not say that these values were simulated. The means and SDs of the recipe
  (27 ± 3, 25 ± 2.5) are not the summaries the paper prints (25.7 ± 4.1 and 22.5 ± 3.2).

Run `python replay.py` (NumPy only). It writes `compare.csv` and exits non-zero on any mismatch.
It prints one line per column, then:

    120 of 120 cells of Table 6 reproduced.

## Published vs generated values

Generated values are rounded as printed; `compare.csv` has the exact values.

<table>
<tr><th rowspan="2">Row</th><th colspan="2">Canal Curvature (°)</th><th colspan="2">Volumetric Canal Size (mm³)</th><th colspan="2">Root Roundness Index</th><th rowspan="2">Fusion Status (Binary)<br>published / generated</th><th rowspan="2">Bifurcation Present<br>published / generated</th><th rowspan="2">Morphotype<br>published / generated</th></tr>
<tr><th>published</th><th>generated</th><th>published</th><th>generated</th><th>published</th><th>generated</th></tr>
<tr><td>1</td><td>28.49014</td><td>28.49014</td><td>28.66412</td><td>28.66412</td><td>0.659539</td><td>0.659539</td><td>1 / 1</td><td>1 / 1</td><td>Simple / Simple</td></tr>
<tr><td>2</td><td>26.58521</td><td>26.58521</td><td>24.43556</td><td>24.43556</td><td>0.636855</td><td>0.636855</td><td>0 / 0</td><td>0 / 0</td><td>Complex / Complex</td></tr>
<tr><td>3</td><td>28.94307</td><td>28.94307</td><td>25.16882</td><td>25.16882</td><td>0.625374</td><td>0.625374</td><td>1 / 1</td><td>1 / 1</td><td>Complex / Complex</td></tr>
<tr><td>4</td><td>31.56909</td><td>31.56909</td><td>21.43813</td><td>21.43813</td><td>0.617956</td><td>0.617956</td><td>0 / 0</td><td>0 / 0</td><td>Complex / Complex</td></tr>
<tr><td>5</td><td>26.29754</td><td>26.29754</td><td>23.63904</td><td>23.63904</td><td>0.570859</td><td>0.570859</td><td>0 / 0</td><td>0 / 0</td><td>Complex / Complex</td></tr>
<tr><td>…</td><td colspan="9">rows 6–15 in <code>compare.csv</code></td></tr>
<tr><td>16</td><td>25.31314</td><td>25.31314</td><td>21.94789</td><td>21.94789</td><td>0.667251</td><td>0.667251</td><td>0 / 0</td><td>0 / 0</td><td>Complex / Complex</td></tr>
<tr><td>17</td><td>23.96151</td><td>23.96151</td><td>25.52216</td><td>25.52216</td><td>0.596431</td><td>0.596431</td><td>0 / 0</td><td>0 / 0</td><td>Complex / Complex</td></tr>
<tr><td>18</td><td>27.94274</td><td>27.94274</td><td>20.10082</td><td>20.10082</td><td>0.617632</td><td>0.617632</td><td>0 / 0</td><td>0 / 0</td><td>Complex / Complex</td></tr>
<tr><td>19</td><td>24.27593</td><td>24.27593</td><td>21.67953</td><td>21.67953</td><td>0.643251</td><td>0.643251</td><td>1 / 1</td><td>0 / 0</td><td>Complex / Complex</td></tr>
<tr><td>20</td><td>22.76309</td><td>22.76309</td><td>25.49215</td><td>25.49215</td><td>0.669022</td><td>0.669022</td><td>0 / 0</td><td>0 / 0</td><td>Simple / Simple</td></tr>
</table>

## Supporting observations (`python checks.py`)

1. **Table 6 has 20 rows; the paper reports n = 100.** The Table 4 caption is "Structured feature
   set for AI model training and validation (n = 100)." Its summaries do not describe Table 6:
   - curvature: Table 6 mean 26.49, SD 2.88; paper 25.7 ± 4.1 (Tables 2 and 4);
   - volume: Table 6 mean 24.34, SD 2.42; paper 22.5 ± 3.2;
   - roundness: Table 6 mean 0.629 (range 0.559–0.672); paper 0.72 / 0.64 / 0.58 at 1 / 2 / 3 mm;
   - fused roots: 8 of 20 (40 %); paper 38 %;
   - bifurcation: 4 of 20 (20 %); paper 27 % at mid-root (Table 1) and 21 % at 3–4 mm (Table 2).
2. **Fig. 8, the decision tree, is fitted to these 20 rows.** Its root node reads samples = 20,
   value = [16, 4]. Its splits, curvature ≤ 28.216 and ≤ 30.436, are the midpoints between
   neighbouring Table 6 curvatures (27.94274 / 28.49014 and 29.3023 / 31.56909). Every node count
   matches: 14 [14, 0], 4 [0, 4] and 2 [2, 0]. This tree classifies all 20 rows correctly. The
   paper reports F1 = 0.87, sensitivity 85.7 % and specificity 89.4 % for its decision tree.
3. **Fig. 7, the ROC curve, is computed from these 20 rows.** Volume against Bifurcation Present
   gives AUC = 0.7656 (4 positives, 16 negatives). The figure legend reads AUC = 0.77, and the
   curve's steps are at the computed points: (FPR, TPR) = (0.0625, 0.25), (0.125, 0.5),
   (0.3125, 0.75) and (0.4375, 1.0).
4. **Fig. 9, the clustering plot, shows these 20 rows.** Its axes are standardised volume and
   roundness, and its five "Cluster 1 (Simple)" points sit at the standardised coordinates
   `checks.py` prints for rows 1, 8, 12, 15 and 20, for example (+0.49, +1.25) and
   (+2.25, −0.45). The comparison is by eye.
5. **The morphotypes do not match the paper's description of them.** Section 2.5 describes the
   simple morphotype as having "a regular canal shape (roundness index > 0.68), a single canal
   orifice, and smaller canal volume". In Table 6 no row has roundness above 0.68, and the Simple
   rows have the larger mean volume: 27.36 against 23.33 mm³.
6. **The fusion comparison is reversed.** Section 3.4 says "fused roots had an average canal
   volume approximately 2.1 mm3 less than their separate-root counterparts". In Table 6 the fused
   rows have the larger mean volume: 25.04 against 23.87 mm³, a difference of +1.17.

## Not explained

- **The other 80 teeth.** The Methods describe 100 molars, and Tables 1–4 report summaries for
  n = 100. Only the 20 rows of Table 6 appear in the article, and they do not match those
  summaries (observation 1). Tables 1–5 hold only summaries and thresholds.
- **The reported model performance.** AUC = 0.81 (Abstract, Sections 2.5, 3.6 and 4) differs from the 0.77 in Fig. 7 and the
  0.7656 computed from Table 6. F1 = 0.87, sensitivity 85.7 % and specificity 89.4 % do not
  follow from the Fig. 8 tree on Table 6, which classifies every row correctly. They may come
  from another data split or from cross-validation; the paper does not say.
- **The Random Forest and SVM scores** (F1 0.88 and 0.86, Section 2.5) and the Pearson
  correlation of volume with root length (r = 0.61, Section 3.4) cannot be checked: Table 6 has
  no root-length column.
- **The cluster labels.** Which of the two clusters is printed "Simple" is a choice made after
  clustering. `replay.py` names the cluster with the higher mean roundness "Simple". Fig. 9's
  legend calls it "Cluster 1"; cluster numbers depend on the clustering call's initialisation,
  whose exact settings the paper does not give.

## Open checks

- Figs. 7–9 were compared by eye with the values `checks.py` prints. No points were digitised.
- Figs. 1 and 4–6 (bar and radar charts of summary values) were not compared.
- One web search found no earlier version of this work (thesis, preprint or conference paper).
- Whether the "(hypothetically)" in Section 3.6 refers to more than the ROC analysis is a
  reading of the text, and a person should judge it.

## Technical notes

- NumPy's legacy `normal()` uses the polar Box–Muller method, which makes normals in pairs. Each
  column has an even count, so no cached value carries between columns. The 60 normals use the
  first 164 32-bit words of the Mersenne Twister state.
- `randint(0, 2)` takes one 32-bit word per value and keeps its lowest bit. Fusion Status is the
  lowest bit of words 164–183. `checks.py` confirms this with `MT19937.random_raw`.

## Status

- Found with `rngdetect` version 0.1.0 (Europe PMC table screen, 2026-11-08).
- Reviewer verdict: *pending*.
- The authors and the journal have not been contacted.
- This repository documents a reproducible numerical match and does not establish how or why the
  values entered the paper.

## About this reproduction

This repository documents one paper. A short script reproduces values that the paper
presents as data or results exactly from a standard random-number generator with a
well-known seed. The scripts are self-contained (NumPy, and MATLAB/GNU Octave or R where the
authors probably used that language), so you do not need to trust any detection tool: run
them and compare the output with the published values.

The match was replayed independently and reviewed against the paper's text. The scripts and
this write-up were prepared with AI assistance (Claude Opus 5.5); `replay.py` fails unless every
cell it reports as reproduced equals the published value, and any published cell that does
not reproduce is listed under "Not explained".

**Reading it.** A reproduced column shows that the published numbers equal a generator's
output. It does not show how they got there. There can be innocent explanations, such as a
placeholder table left in by mistake, a disclosed simulation we missed, or undisclosed
anonymisation. The sections above state what the paper says about the values and what is
still unexplained.

<!-- rngdetect-kit:start -->
## Generator details

Every block the `rngdetect` screen matched in this paper, with the call that regenerates it.
`rngdetect_replay_kit/` replays each block in a fresh session and checks it cell by cell against the
published values (`published_values.csv` gives each value's sheet and cell). The kit is
written automatically from the screen's fits and covers only those blocks; the sections above
cover the rest of the reproduction.

| block | where | Python (NumPy) | MATLAB / R | stream positions | values reproduced |
|---|---|---|---|---|---|
| F1B1 | Table 6, column 'Canal Curvature (Â°)' | `np.random.seed(42)`, then `np.random.normal(27, 3, 20)` | — | 0–19 | 20 of 20 |
| F1B2 | Table 6, column 'Volumetric Canal Size (mmÂ3)' | `np.random.seed(42)`, then `np.random.normal(25, 2.5, 40)` | — | 20–39 | 20 of 20 |
| F1B3 | Table 6, column 'Root Roundness Index' | `np.random.seed(42)`, then `np.random.normal(0.63, 0.04, 60)` | — | 40–59 | 20 of 20 |

- **Stream positions** are 0-based draws after seeding. A block starting at position *k* takes
  the values that follow the first *k* draws; the code draws through the block's last position
  and keeps the block's slice (see `replay.py`).
- **Consecutive blocks.** Blocks under one seed whose positions follow on from each other are
  consistent with one run of the generator drawing them in order.
- **Normal draws** count standard-normal values (NumPy's legacy polar method, generated in pairs).
<!-- rngdetect-kit:end -->

## Files

| file | contents |
|---|---|
| `README.md` | this write-up |
| `table6.csv` | Table 6 as printed, with a row number |
| `replay.py` | regenerates all 120 cells with NumPy and writes `compare.csv` |
| `compare.csv` | published, generated and diff for every cell |
| `checks.py` | summaries, the Fig. 7 and Fig. 8 checks, the morphotype clustering and stream bookkeeping |
| `requirements.txt` | `numpy` |
| `rngdetect_replay_kit/` | the `rngdetect` replay kit: `published_values.csv` (each matched value with its sheet and cell), `replay.py`, and the `compare.csv` they write |

## Run

```
pip install -r requirements.txt
python replay.py
python checks.py
cd rngdetect_replay_kit && python replay.py
```

**Funding stated** (Funding). "Self funded project."
