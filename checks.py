"""Consistency checks on the Figure 20 dots that need no random-number generator beyond replay.py.

Run:  python checks.py        (needs only numpy; reads figure_points.csv, table2.csv, compare.csv)
"""

import csv
from pathlib import Path

import numpy as np

import replay as R

HERE = Path(__file__).resolve().parent
pts = {}
for r in csv.DictReader(open(HERE / "figure_points.csv", encoding="utf-8")):
    pts.setdefault((R.PANELS.index(r["Panel"]), R.METHODS.index(r["Method"])), []).append(r)
val = {k: np.array([float(r["Value"]) for r in v]) for k, v in pts.items()}
ypt = {k: np.array([float(r["y_pt"]) for r in v]) for k, v in pts.items()}
ptu = {p: abs(np.polyfit(np.concatenate([val[(p, m)] for m in range(5)]),
                         np.concatenate([ypt[(p, m)] for m in range(5)]), 1)[0]) for p in range(4)}   # pt per unit
t2rows = list(csv.DictReader(open(HERE / "table2.csv")))
table2 = {r["Method"]: [float(r[c]) for c in ("Accuracy", "Precision", "Recall", "F1")] for r in t2rows}
t2dec = {r["Method"]: [len(r[c].split(".")[1]) for c in ("Accuracy", "Precision", "Recall", "F1")] for r in t2rows}
gen, raw, dropped = R.generate()
names = list(table2)

sizes = sorted({len(v) for v in val.values()})
print(f"1. Dots per group: {len(val)} groups (4 panels x 5 methods) with {sizes} dots each, 1,000 in all; the text says "
      "'conducted 100 tests on the test set'.")

# 2. Table 2 against the confusion matrices of Figure 19 (page 16: TN, FP, FN, TP, read from the figure)
CM = {"CNN-Bispectrum": (236, 14, 17, 233), "CNN-STFT": (223, 27, 21, 229), "CNN-CWT": (215, 35, 18, 232),
      "CNN-SDP": (224, 26, 19, 231), "CNN-Imposed Method": (241, 9, 7, 243)}
n_eq = 0
for nm, (tn, fp, fn, tp) in CM.items():
    acc, prec, rec = (tn + tp) / (tn + fp + fn + tp), tp / (tp + fp), tp / (tp + fn)
    f1 = 2 * prec * rec / (prec + rec)
    n_eq += sum(round(a, d) == b for a, b, d in zip((acc, prec, rec, f1), table2[nm], t2dec[nm]))
print(f"2. Table 2 against the Figure 19 confusion matrices (500 test samples each): {n_eq} of 20 entries equal "
      "accuracy, precision, recall and F1 computed from the matrix, rounded to the digits Table 2 prints "
      "(CNN-SDP precision is printed 0.90 for 231/257 = 0.8988).")

# 3. Table 2 against the constants of the recipe and the means of the dots
const = {}                              # (panel, method) -> Table 2 value of that panel's metric
n_const = n_mean = 0
lines = []
for p in range(4):
    for m in range(5):
        t = table2[names[m]][p]
        c = R.BISP[p][1][0] if m == 0 else R.MEAN_SD[p][m - 1][0]          # Bispectrum: lo of the middle block
        n_const += round(c, 3) == round(t, 3)
        n_mean += abs(val[(p, m)].mean() - t) < 0.0005
        lines.append(abs(c - t))
n_b = sum(round(R.BISP[p][1][0], 3) == table2["CNN-Bispectrum"][p] for p in range(4))
print(f"3. Table 2 against the recipe: the Bispectrum entry equals the lower bound of the 30-dot block in {n_b} of 4 "
      f"panels; over all 20 cells {n_const} equal the recipe's constant (block lower bound or mean), the largest "
      f"difference is {max(lines):.3f}; the mean of the plotted dots is within 0.0005 of Table 2 in {n_mean} of 20.")

# 4. Round constants: free least-squares fit of each block of plotted dots to its raw draws
off = []
for p in range(4):
    for m in range(5):
        v = val[(p, m)]
        if m == 0:
            i = 0
            for (lo, wd), u in zip(R.BISP[p], raw[(p, 0)]):
                seg = v[i:i + len(u)]; i += len(u)
                b, a = np.polyfit(u, seg, 1); off += [abs(a - lo), abs(a + b - lo - wd)]
        else:
            b, a = np.polyfit(raw[(p, m)], v, 1)
            off += [abs(a - R.MEAN_SD[p][m - 1][0]), abs(b - R.MEAN_SD[p][m - 1][1]) * 10]
print(f"4. Round constants: fitted freely, the 3 blocks x 4 Bispectrum panels give bounds within "
      f"{max(off[:24]):.1e} of 3-decimal values; the 16 means are within {max(off[24::2]):.1e} of 3-decimal values "
      f"and the 16 sds within {max(off[25::2]) / 10:.1e} of 4-decimal values (axis units; 1 pt is about 0.0013 units).")

# 5. Other seeds: how many seeds reproduce a group
rng_seeds = range(0, 10000)
hits = {}
for p in range(4):
    ok = []
    for s in rng_seeds:
        rs = np.random.RandomState(s)
        good = True
        i = 0
        for n in (10, 30, 10):
            u = rs.random_sample(n); seg = val[(p, 0)][i:i + n]; i += n
            b, a = np.polyfit(u, seg, 1)
            if np.abs(a + b * u - seg).max() * ptu[p] > R.TOL_PT:
                good = False; break
        if good: ok.append(s)
    hits[p] = ok
hits_n = []
for sd in range(0, 1000):                      # panel (d): rand(50) then four randn(50) groups, no drops
    st = R.Stream(sd); st.rand(50); good = True
    for m in range(1, 5):
        z = st.randn(50); b, a_ = np.polyfit(z, val[(3, m)], 1)
        if np.abs(a_ + b * z - val[(3, m)]).max() * ptu[3] > R.TOL_PT:
            good = False; break
    if good: hits_n.append(sd)
print("5. Other seeds: of seeds 0 to 9,999, those whose rand stream fits all three Bispectrum blocks of a panel "
      "within %.2f pt with free bounds: %s. For panel (d) F1, of seeds 0 to 999, those whose stream fits all four randn groups "
      "after rand(50) with free mean and sd: %s." % (R.TOL_PT, "; ".join(f"{R.PANELS[p]} {hits[p]}" for p in range(4)), hits_n))

# 7. Draws that no dot shows
bits = []
for (p, m), z in dropped.items():
    if not len(z): continue
    top = (gen[(p, m)].max() - R.MEAN_SD[p][m - 1][0]) / R.MEAN_SD[p][m - 1][1]
    bits.append(f"{R.PANELS[p]} {R.METHODS[m]}: z = " + ", ".join(f"{x:.2f}" for x in z) + f" (largest plotted dot z = {top:.2f})")
print("6. Draws consumed by the stream but not plotted (5 in 3 groups; every other group uses 50 consecutive draws): "
      + "; ".join(bits) + ". All are above the group's largest plotted dot.")

# 7. Panels (c) and (d) share seed 12
rr = []
for m in range(5):
    if m == 0:
        i = 0
        for n in (10, 30, 10):
            rr.append(np.corrcoef(val[(2, 0)][i:i + n], val[(3, 0)][i:i + n])[0, 1]); i += n
print("7. Panels (c) Recall and (d) F1 both use seed 12: the dots of each Bispectrum block are exact linear "
      f"transforms of one another within the block (r = {', '.join(f'{x:.6f}' for x in rr)}).")

# 8. F1 against precision and recall, dot by dot
rows = []
for m in range(5):
    pr, rc, f1 = val[(1, m)], val[(2, m)], val[(3, m)]
    hm = 2 * pr * rc / (pr + rc)
    rows.append((R.METHODS[m], np.corrcoef(f1, hm)[0, 1], np.abs(f1 - hm).mean()))
print("8. If dot k of panels (b), (c) and (d) were one run's precision, recall and F1, F1 would follow 2PR/(P+R) of the same dot. "
      "Correlation of the F1 dots with the harmonic mean of the precision and recall dots (same dot number), and the "
      "mean absolute difference: " + "; ".join(f"{n} r = {r:.2f}, {d:.4f}" for n, r, d in rows) + ".")

# 9. Position quantisation
d = np.array([float(r["diff_pt"]) for r in csv.DictReader(open(HERE / "compare.csv"))])
print(f"9. Plotted minus generated y position, all 1,000 dots: from {d.min():.4f} to {d.max():.4f} pt, mean {d.mean():.4f} "
      "(a one-sided band about as wide as the roughly 0.03 pt step of the figure's vector coordinates).")

# 10. The boxes of Figure 20 against the plotted dots (figure_boxes.csv: the box edges are drawn rectangles)
ratio, off = [], []
for r in csv.DictReader(open(HERE / "figure_boxes.csv")):
    p, m = R.PANELS.index(r["Panel"]), R.METHODS.index(r["Method"])
    q1, q3 = np.percentile(val[(p, m)], [25, 75])
    hi, lo = float(r["box_upper_value"]), float(r["box_lower_value"])
    ratio.append((hi - lo) / (q3 - q1))
    off.append(max(abs(hi - q3), abs(lo - q1)) * ptu[p])
print(f"10. Box edges against the quartiles of the plotted dots (20 boxes): the box is {min(ratio):.2f} to {max(ratio):.2f} "
      f"times as tall as the dots' interquartile range (median {np.median(ratio):.2f}); an edge differs from the "
      f"corresponding dot quartile by {min(off):.2f} to {max(off):.2f} pt, so the boxes do not equal the quartiles of "
      "these 50 dots.")
