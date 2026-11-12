"""Regenerate Table 6 of Dev et al. 2025 (J Oral Biol Craniofac Res 15:1681-1689) with NumPy.

One program, seeded once:
    np.random.seed(42)
    curvature = np.random.normal(27, 3, 20)       # Canal Curvature (deg)
    volume    = np.random.normal(25, 2.5, 20)     # Volumetric Canal Size (mm3)
    roundness = np.random.normal(0.63, 0.04, 20)  # Root Roundness Index
    fusion    = np.random.randint(0, 2, 20)       # Fusion Status (Binary)
then two columns computed from those:
    bifurcation = (curvature > 28) & (volume > 24)
    morphotype  = 2-means clusters of the standardised (volume, roundness) pairs; the cluster
                  with the higher mean roundness is "Simple", the other "Complex".

The 2-means partition is found by trying every split of the 20 rows into two groups (NumPy
only), so no clustering library is needed. Reads table6.csv, writes compare.csv and exits
non-zero unless every one of the 120 cells equals the published value at its printed precision.
"""

import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
N = 20

# --- the generated table -------------------------------------------------------------------
rs = np.random.RandomState(42)          # = np.random.seed(42) with the legacy np.random.* API
curvature = rs.normal(27, 3, N)
volume = rs.normal(25, 2.5, N)
roundness = rs.normal(0.63, 0.04, N)
fusion = rs.randint(0, 2, N)

bifurcation = ((curvature > 28) & (volume > 24)).astype(int)


def two_means(X):
    """Minimum within-cluster sum of squares split of the rows of X into two groups."""
    n = len(X)
    masks = np.arange(1, 2 ** (n - 1), dtype=np.int64)          # last row fixed in group 0
    g1 = ((masks[:, None] >> np.arange(n - 1)) & 1).astype(bool)
    g1 = np.concatenate([g1, np.zeros((len(masks), 1), bool)], axis=1)
    n1 = g1.sum(1)
    s1 = g1.astype(float) @ X
    s0 = X.sum(0) - s1
    inertia = (X ** 2).sum() - (s1 ** 2).sum(1) / n1 - (s0 ** 2).sum(1) / (n - n1)
    return g1[inertia.argmin()]


X = np.column_stack([volume, roundness])
X = (X - X.mean(0)) / X.std(0)                  # sklearn StandardScaler
group = two_means(X)
simple = group if roundness[group].mean() > roundness[~group].mean() else ~group
morphotype = np.where(simple, "Simple", "Complex")

# --- compare with the published table ------------------------------------------------------
rows = list(csv.DictReader(open(HERE / "table6.csv", encoding="utf-8")))
COLS = [  # (column in table6.csv, short name for compare.csv, generated values, numeric?)
    ("Canal Curvature (°)", "curvature", curvature, True),
    ("Volumetric Canal Size (mm3)", "volume", volume, True),
    ("Root Roundness Index", "roundness", roundness, True),
    ("Fusion Status (Binary)", "fusion", fusion, True),
    ("Bifurcation Present", "bifurcation", bifurcation, False),
    ("Morphotype", "morphotype", morphotype, False),
]

header = ["row"]
for _, short, _, _ in COLS:
    header += [f"{short}_published", f"{short}_generated", f"{short}_diff"]
out, ok = [], {c[0]: 0 for c in COLS}
for i, r in enumerate(rows):
    line = [r["Row"]]
    for col, short, gen, numeric in COLS:
        text = r[col]
        if numeric:
            g = float(gen[i])
            decimals = len(text.split(".")[1]) if "." in text else 0
            hit = abs(float(text) - g) <= 0.5 * 10 ** -decimals * (1 + 1e-9)
            d = float(text) - g
            line += [text, repr(g) if col != "Fusion Status (Binary)" else str(int(gen[i])),
                     "0" if d == 0 else f"{d:.2e}"]
        else:
            g = str(gen[i])
            hit = g == text
            line += [text, g, ""]
        ok[col] += hit
    out.append(line)

with open(HERE / "compare.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(header)
    w.writerows(out)

total = sum(ok.values())
for col, _, _, _ in COLS:
    print(f"{col}: {ok[col]} of {len(rows)} cells reproduced")
print(f"{total} of {len(rows) * len(COLS)} cells of Table 6 reproduced.")
sys.exit(0 if total == len(rows) * len(COLS) else 1)
