"""Consistency checks on Table 6 of Dev et al. 2025 that need no random-number generator, plus
the stream bookkeeping behind replay.py. NumPy only. Reads table6.csv (the published table).

Every number quoted from the paper below is in the article text, its tables, or the figure
labels of Figs. 7-9 (the figures are images; their labels were read off the published PDF).
"""

import csv
import itertools
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
rows = list(csv.DictReader(open(HERE / "table6.csv", encoding="utf-8")))
C = "Canal Curvature (°)"
V = "Volumetric Canal Size (mm3)"
R = "Root Roundness Index"
curv = np.array([float(r[C]) for r in rows])
vol = np.array([float(r[V]) for r in rows])
rnd = np.array([float(r[R]) for r in rows])
fus = np.array([int(r["Fusion Status (Binary)"]) for r in rows])
bif = np.array([int(r["Bifurcation Present"]) for r in rows])
simple = np.array([r["Morphotype"] == "Simple" for r in rows])
n = len(rows)


def head(k, title):
    print(f"\n{k}. {title}")


def two_means_inertia(X):
    m = len(X)
    masks = np.arange(1, 2 ** (m - 1), dtype=np.int64)
    g1 = ((masks[:, None] >> np.arange(m - 1)) & 1).astype(bool)
    g1 = np.concatenate([g1, np.zeros((len(masks), 1), bool)], axis=1)
    n1 = g1.sum(1)
    s1 = g1.astype(float) @ X
    s0 = X.sum(0) - s1
    return g1, (X ** 2).sum() - (s1 ** 2).sum(1) / n1 - (s0 ** 2).sum(1) / (m - n1)


def std(X):
    return (X - X.mean(0)) / X.std(0)


print(f"Table 6: {n} rows")

head(1, "Printed precision")
for col in (C, V, R):
    dec = [len(r[col].split(".")[1]) for r in rows]
    width = max(len(r[col]) for r in rows)
    print(f"   {col}: {min(dec)}-{max(dec)} decimals printed, at most {width} characters per cell")
print("   Curvature and volume are rounded to 5 decimals, roundness to 6, with trailing zeros"
      " dropped (e.g. '29.3023', '23.4984', '0.67124').")

head(2, "Table 6 against the summaries the paper reports (n = 100)")
for name, x, paper in (("Canal curvature", curv, "25.7 ± 4.1 (Tables 2 and 4)"),
                       ("Volumetric canal size", vol, "22.5 ± 3.2 (Tables 2 and 4)")):
    print(f"   {name}: Table 6 mean {x.mean():.2f}, SD {x.std(ddof=1):.2f}; paper {paper}")
print(f"   Root roundness index: Table 6 mean {rnd.mean():.3f}, range {rnd.min():.3f}-{rnd.max():.3f};"
      " paper 0.72 / 0.64 / 0.58 at 1 / 2 / 3 mm (Tables 3 and 4)")
print(f"   Fused roots: {fus.sum()} of {n} ({100 * fus.mean():.0f} %); paper 38 % (Tables 1 and 4)")
print(f"   Bifurcation present: {bif.sum()} of {n} ({100 * bif.mean():.0f} %); paper 27 % at mid-root"
      " (Table 1), 21 % at 3-4 mm (Table 2)")
d = vol[fus == 1].mean() - vol[fus == 0].mean()
print(f"   Mean volume, fused {vol[fus == 1].mean():.2f} vs separate {vol[fus == 0].mean():.2f}:"
      f" fused minus separate = {d:+.2f} mm3; paper: fused roots about 2.1 mm3 less (Section 3.4)")

head(3, "Bifurcation Present is a rule on two other columns")
rule = ((curv > 28) & (vol > 24)).astype(int)
print(f"   (curvature > 28) and (volume > 24) equals the published column in {(rule == bif).sum()} of {n} rows")
print("   Section 3.6: 'Key decision splits included canal curvature greater than 28 deg and canal"
      " volume exceeding 24 mm3'")
print(f"   closest values to the cut-offs: curvature {curv[np.abs(curv - 28).argmin()]} (28),"
      f" volume {vol[np.abs(vol - 24).argmin()]} (24)")

head(4, "Fig. 8 (decision tree) is fitted to these 20 rows")
s = np.sort(curv)
cut1 = (s[s <= 28][-1] + s[s > 28][0]) / 2
left, right = curv <= cut1, curv > cut1
s2 = np.sort(curv[right])
cut2 = (s2[s2 <= 30][-1] + s2[s2 > 30][0]) / 2
rl, rr = right & (curv <= cut2), right & (curv > cut2)
print(f"   root: samples {n}, value [{(bif == 0).sum()}, {bif.sum()}]   (Fig. 8: samples = 20, value = [16, 4])")
print(f"   split 1: curvature <= {cut1:.5f}, midpoint of {s[s <= 28][-1]} and {s[s > 28][0]}   (Fig. 8: <= 28.216)")
print(f"      left: samples {left.sum()}, value [{(bif[left] == 0).sum()}, {bif[left].sum()}]   (Fig. 8: 14, [14, 0])")
print(f"   split 2: curvature <= {cut2:.5f}, midpoint of {s2[s2 <= 30][-1]} and {s2[s2 > 30][0]}   (Fig. 8: <= 30.436)")
print(f"      left: samples {rl.sum()}, value [{(bif[rl] == 0).sum()}, {bif[rl].sum()}]   (Fig. 8: 4, [0, 4])")
print(f"      right: samples {rr.sum()}, value [{(bif[rr] == 0).sum()}, {bif[rr].sum()}]   (Fig. 8: 2, [2, 0])")
pred = (right & (curv <= cut2)).astype(int)
print(f"   this tree classifies {(pred == bif).sum()} of {n} rows correctly; the paper reports"
      " F1 = 0.87 for its decision tree")

head(5, "Fig. 7 (ROC, volume vs bifurcation) is computed from these 20 rows")
pos, neg = vol[bif == 1], vol[bif == 0]
auc = ((pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()) / (len(pos) * len(neg))
print(f"   AUC from Table 6 = {auc:.4f} ({len(pos)} positives, {len(neg)} negatives);"
      " Fig. 7 legend: AUC = 0.77; text: AUC = 0.81 (Abstract, Sections 2.5, 3.6, 4)")
order = np.argsort(-vol)
tp = np.cumsum(bif[order]) / len(pos)
fp = np.cumsum(1 - bif[order]) / len(neg)
steps = [(round(float(fp[i]), 4), round(float(tp[i]), 2)) for i in range(n) if bif[order][i] == 1]
print(f"   ROC points where the true positive rate rises (FPR, TPR): {steps}")

head(6, "Morphotype is the 2-means clustering of standardised volume and roundness")
names = {"curvature": curv, "volume": vol, "roundness": rnd, "fusion": fus, "bifurcation": bif}
found = []
for k in range(1, 6):
    for sub in itertools.combinations(names, k):
        X = std(np.column_stack([names[c] for c in sub]).astype(float))
        if np.any(~np.isfinite(X)):
            continue
        g, inert = two_means_inertia(X)
        best = g[inert.argmin()]
        if (best == simple).all() or (best == ~simple).all():
            found.append(" + ".join(sub))
print(f"   feature sets whose best 2-cluster split is the published Simple/Complex split: {found}")
X = std(np.column_stack([vol, rnd]))
g, inert = two_means_inertia(X)
srt = np.sort(inert)
m1, m0 = X[simple].mean(0), X[~simple].mean(0)
closer = (((X - m1) ** 2).sum(1) < ((X - m0) ** 2).sum(1))
print(f"   (volume, roundness): best split inertia {srt[0]:.3f}, next best {srt[1]:.3f};"
      f" each row is nearer its own cluster centre: {(closer == simple).all()}")
print(f"   Simple rows: {int(simple.sum())} (rows {', '.join(r['Row'] for r, s_ in zip(rows, simple) if s_)})")
print(f"   mean volume Simple {vol[simple].mean():.2f} vs Complex {vol[~simple].mean():.2f};"
      f" mean roundness Simple {rnd[simple].mean():.3f} vs Complex {rnd[~simple].mean():.3f}")
print(f"   rows with roundness > 0.68: {(rnd > 0.68).sum()} (Section 2.5 describes the simple"
      " morphotype by 'roundness index > 0.68' and 'smaller canal volume')")
print("   standardised (volume, roundness) of the Simple rows, as plotted in Fig. 9:")
for i in np.where(simple)[0]:
    print(f"      row {rows[i]['Row']}: ({X[i, 0]:+.2f}, {X[i, 1]:+.2f})")
try:
    from sklearn.cluster import KMeans  # optional: only to show the library gives the same split
    import sklearn
    lab = KMeans(n_clusters=2, random_state=42, n_init=10).fit_predict(X)
    same = (lab.astype(bool) == simple).all() or (lab.astype(bool) == ~simple).all()
    print(f"   scikit-learn {sklearn.__version__} KMeans(n_clusters=2, random_state=42) on the same"
          f" standardised pairs gives the published split: {same}")
except ImportError:
    print("   (scikit-learn not installed: KMeans comparison skipped)")
lo = X[:, 1].argmin()
print(f"   lowest roundness point: row {rows[lo]['Row']} at ({X[lo, 0]:+.2f}, {X[lo, 1]:+.2f})")

head(7, "One NumPy stream, drawn in column order (technical)")
rs = np.random.RandomState(42)
c, v, r = rs.normal(27, 3, n), rs.normal(25, 2.5, n), rs.normal(0.63, 0.04, n)
st = rs.get_state()
print(f"   after the 60 normals: MT19937 word position {st[2]} of 624 (first refill),"
      f" no cached normal: {st[3] == 0}")
bg = np.random.MT19937()
bg.state = {"bit_generator": "MT19937", "state": {"key": st[1], "pos": st[2]}}
words = bg.random_raw(n)
print(f"   lowest bit of the next {n} 32-bit words equals Fusion Status in"
      f" {(words & 1 == fus).sum()} of {n} rows (randint(0, 2) takes one word per value)")
print(f"   np.random.randint(0, 2, 20) at that point equals Fusion Status in {(rs.randint(0, 2, n) == fus).sum()} of {n} rows")
