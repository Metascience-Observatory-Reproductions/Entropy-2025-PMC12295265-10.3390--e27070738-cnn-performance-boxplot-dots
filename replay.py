"""Regenerate the plotted dots of Figure 20 (panels a-d) from MATLAB's rng(seed); rand; randn.

Paper: "Harmonic Aggregation Entropy: A Highly Discriminative Harmonic Feature Estimator for Time
Series", Entropy 27(7), 738 (2025), https://doi.org/10.3390/e27070738

figure_points.csv holds the 1,000 dots read off page 17 of the article PDF (see extract_points.py):
panel, method, dot number, page position and the value on the y axis ("published" below).  Every
panel is one MATLAB stream, seeded with rng(seed) (seeds 2, 8, 12, 12):

    Bispectrum        lo + width * rand(n, 1) in three blocks of 10, 30 and 10 dots
    STFT, CWT, SDP,   mean + sd * randn(50, 1), drawn in this order from the same stream;
    Imposed Method    a few draws are not plotted (drop below)

This script rebuilds the stream with NumPy only (MATLAB's rng(seed) is the Mersenne Twister
initialised with init_genrand(seed); rand is two 32-bit words per double; randn is the 256-layer
Marsaglia-Tsang ziggurat on 2 words per try), applies the recipe and compares with the published
dots.  A dot is reproduced when its drawn y position lies within TOL_PT points of the generated one
(the figure's coordinates are quantised, see README).  Writes compare.csv (published, generated,
diff per dot), prints a summary whose last line reads "N of N ..." and exits non-zero on any mismatch.

Run:  python replay.py        (needs only numpy)
"""

import csv
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TOL_PT = 0.04                      # allowed difference in y position, in PDF points (1/72 inch)
PANELS = ["(a) Accuracy", "(b) Precision", "(c) Recall", "(d) F1"]
METHODS = ["Bispectrum", "STFT", "CWT", "SDP", "Imposed Method"]
SEED = [2, 8, 12, 12]
# Bispectrum: [lo, width] of the three blocks (10, 30 and 10 consecutive rand draws)
BISP = [[(0.930, 0.030), (0.938, 0.010), (0.945, 0.005)],
        [(0.935, 0.030), (0.943, 0.010), (0.950, 0.005)],
        [(0.927, 0.030), (0.932, 0.010), (0.938, 0.005)],
        [(0.933, 0.030), (0.938, 0.010), (0.942, 0.005)]]
# STFT, CWT, SDP, Imposed Method: [mean, sd]
MEAN_SD = [[(0.900, 0.0020), (0.895, 0.0017), (0.902, 0.0040), (0.968, 0.0015)],
           [(0.894, 0.0020), (0.870, 0.0020), (0.898, 0.0030), (0.964, 0.0019)],
           [(0.915, 0.0020), (0.925, 0.0020), (0.924, 0.0030), (0.972, 0.0016)],
           [(0.903, 0.0020), (0.896, 0.0020), (0.910, 0.0030), (0.968, 0.0015)]]
# draws of a group's randn(50 + len(drop)) that no dot shows (0-based), per panel and method
DROP = {(0, 1): [8], (1, 3): [49], (2, 1): [24, 41, 45]}


# ---------------------------------------------------------------- MATLAB's rand and randn, in NumPy ----
R_TAIL = 3.6541528853610088        # start of the ziggurat tail


def _tables():
    M = 2.0 ** 52
    v = R_TAIL * math.exp(-R_TAIL ** 2 / 2) + math.sqrt(math.pi / 2) * math.erfc(R_TAIL / math.sqrt(2))
    w, k, f = [0.0] * 256, [0.0] * 256, [0.0] * 256
    x1 = R_TAIL
    w[255], f[255] = x1 / M, math.exp(-0.5 * x1 * x1)
    k[0], w[0], f[0] = int(x1 * f[255] / v * M), v / f[255] / M, 1.0
    for i in range(254, 0, -1):
        x = math.sqrt(-2 * math.log(v / x1 + f[i + 1]))
        k[i + 1], w[i], f[i] = int(x / x1 * M), x / M, math.exp(-0.5 * x * x)
        x1 = x
    k[1] = 0.0
    return w, k, f


W, K, F = _tables()


class Stream:
    """The 32-bit words of MT19937 after rng(seed), consumed by rand and randn in call order."""

    def __init__(self, seed, n_words=2000):
        self.w = [int(x) for x in np.random.RandomState(seed).randint(0, 2 ** 32, size=n_words, dtype=np.uint32)]
        self.pos = 0

    def word(self):
        self.pos += 1
        return self.w[self.pos - 1]

    def u53(self):
        a, b = self.word() >> 5, self.word() >> 6
        return (a * 67108864.0 + b) / 9007199254740992.0

    def rand(self, n):
        return np.array([self.u53() for _ in range(n)])

    def randn(self, n):
        out = np.empty(n)
        for j in range(n):
            while True:
                a, b = self.word(), self.word()
                layer = ((b >> 24) + 1) & 255
                q = (((a >> 3) << 24) | (b & 0xFFFFFF)) - 2 ** 52
                x = q * W[layer]
                if abs(q) < K[layer]:
                    break
                if layer == 0:                                         # tail
                    while True:
                        xx, yy = -math.log(self.u53()) / R_TAIL, -math.log(self.u53())
                        if yy + yy >= xx * xx:
                            break
                    x = (R_TAIL + xx) if q > 0 else -(R_TAIL + xx)
                    break
                if F[layer] + self.u53() * (F[layer - 1] - F[layer]) < math.exp(-0.5 * x * x):
                    break
            out[j] = x
        return out


def generate():
    """(values, raw, dropped): values {(panel, method): 50 values}; raw the draws behind them (three rand
    blocks for Bispectrum, the 50 plotted randn draws otherwise); dropped the randn draws not plotted."""
    out, raw, dropped = {}, {}, {}
    for p in range(4):
        s = Stream(SEED[p])
        blocks = [s.rand(n) for n in (10, 30, 10)]
        raw[(p, 0)] = blocks
        out[(p, 0)] = np.concatenate([lo + wd * u for (lo, wd), u in zip(BISP[p], blocks)])
        for m in range(1, 5):
            drop = DROP.get((p, m), [])
            z = s.randn(50 + len(drop))
            dropped[(p, m)] = z[drop]
            z = np.delete(z, drop)
            mean, sd = MEAN_SD[p][m - 1]
            raw[(p, m)] = z
            out[(p, m)] = mean + sd * z
    return out, raw, dropped


def main():
    rows = list(csv.DictReader(open(HERE / "figure_points.csv", encoding="utf-8")))
    gen = generate()[0]
    pts = {}
    for r in rows:
        pts.setdefault((PANELS.index(r["Panel"]), METHODS.index(r["Method"])), []).append(r)
    out, n_ok, worst = [], 0, 0.0
    for p in range(4):
        ys = np.array([float(r["y_pt"]) for m in range(5) for r in pts[(p, m)]])
        vs = np.array([float(r["Value"]) for m in range(5) for r in pts[(p, m)]])
        pt_per_unit = abs(np.polyfit(vs, ys, 1)[0])          # page points per axis unit of this panel
        for m in range(5):
            for k, r in enumerate(pts[(p, m)]):
                pub, g = float(r["Value"]), float(gen[(p, m)][k])
                d = pub - g
                ok = abs(d) * pt_per_unit <= TOL_PT
                n_ok += ok
                worst = max(worst, abs(d) * pt_per_unit)
                out.append({"Panel": PANELS[p], "Method": METHODS[m], "Dot": k + 1, "published": r["Value"],
                            "generated": repr(g), "diff": "0" if d == 0 else f"{d:.2e}",
                            "diff_pt": f"{d * pt_per_unit:.4f}"})
    with open(HERE / "compare.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(out[0]))
        w.writeheader()
        w.writerows(out)
    print(f"largest difference {worst:.4f} pt (tolerance {TOL_PT} pt); compare.csv has {len(out)} dots")
    for p in range(4):
        print(f"  {PANELS[p]}: seed {SEED[p]}, " + ", ".join(
            f"{METHODS[m]} {sum(abs(float(r['Value']) - float(gen[(p, m)][k])) for k, r in enumerate(pts[(p, m)])) / 50:.1e}"
            for m in range(5)) + "  (mean |published - generated| per method, axis units)")
    print(f"{n_ok} of {len(out)} plotted dots reproduced within {TOL_PT} pt (MATLAB rng seeds 2, 8, 12, 12; "
          f"{sum(len(v) for v in DROP.values())} draws not plotted)")
    return 0 if n_ok == len(out) else 1


if __name__ == "__main__":
    sys.exit(main())
