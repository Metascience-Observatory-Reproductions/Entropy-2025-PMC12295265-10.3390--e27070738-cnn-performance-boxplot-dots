"""Figure 16 (page 15 of the article PDF): the same kind of box plots with 50 dots per method and panel
for five bispectrum integration methods (RIB, AIB, CIB, SIB, DBIB).  Reads the dots, converts them to
axis units, and searches the same generators as replay.py for runs of 6 dots that lie on a stream.

Optional step (needs PyMuPDF and sources/10.3390--e27070738.pdf); its output is in screen/scan_pdf_output.txt:

    pip install pymupdf
    python scan_pdf.py > screen/scan_pdf_output.txt
"""

import sys
from pathlib import Path

import fitz  # PyMuPDF
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

import replay as R

HERE = Path(__file__).resolve().parent
PDF = HERE / "sources" / "10.3390--e27070738.pdf"
METHODS = ["RIB", "AIB", "CIB", "SIB", "DBIB"]
PANELS = ["(a) Accuracy", "(b) Precision", "(c) Recall", "(d) F1"]
# axis calibration read from the tick marks: (y of a labelled tick in pt, its value, axis units per pt)
AXIS = {"(a) Accuracy": (86.737, 1.00, 0.05 / 22.112), "(b) Precision": (97.777, 0.95, 0.05 / 22.112),
        "(c) Recall": (242.657, 1.00, 0.05 / 22.112), "(d) F1": (243.071, 0.95, 0.05 / 30.366)}
TOL_PT = 0.06                    # looser than replay.py: the dots of this figure are drawn with a larger step
W = 6


def read_groups():
    page = fitz.open(PDF)[14]
    cols = {}
    for d in page.get_drawings():
        r = d["rect"]
        if d.get("fill") and len(d["items"]) == 4 and abs(r.width - 0.93) < 0.03 and abs(r.height - 0.93) < 0.03:
            cols.setdefault(tuple(round(c, 3) for c in d["fill"]), []).append(((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2))
    groups = {}
    for gi, c in enumerate(sorted(cols, key=lambda c: min(x for x, _ in cols[c]))):
        a = np.array(cols[c])
        for side, pans in (("L", PANELS[0::2]), ("R", PANELS[1::2])):
            s = a[(a[:, 0] < 390) == (side == "L")]
            for part, pn in zip((slice(0, 50), slice(50, 100)), pans):
                y0, v0, k = AXIS[pn]
                groups[(pn, METHODS[gi])] = (s[part][:, 1], v0 - (s[part][:, 1] - y0) * k, 1 / k)
    return groups


def window_fit(stream, y):
    """smallest worst-case residual (pt) of a line y = a + b * stream over all window positions."""
    S = sliding_window_view(stream, W)
    sc = S - S.mean(1, keepdims=True)
    yc = y - y.mean()
    b = (sc @ yc) / (sc ** 2).sum(1)
    return np.abs(yc[None, :] - b[:, None] * sc).max(1)


def main():
    groups = read_groups()
    print(f"{len(groups)} groups of {sorted({len(v[0]) for v in groups.values()})} dots read from page 15")
    for pn in PANELS:
        print(f"  {pn}: mean of the dots " + ", ".join(f"{m} {groups[(pn, m)][1].mean():.4f}" for m in METHODS))
    print("  Figure 17 confusion matrix of CNN-DBIB (page 15): TN 236, FP 14, FN 12, TP 238 -> accuracy "
          f"{(236 + 238) / 500:.3f}, precision {238 / (238 + 14):.3f}, recall {238 / (238 + 12):.3f}")
    starts = (12, 24)
    hits = []
    for seed in range(300):                                       # rand and numpy normals, any stream position
        rs = np.random.RandomState(seed); u = rs.random_sample(1000)
        rs = np.random.RandomState(seed); z = rs.standard_normal(1000)
        for kind, st in (("rand", u), ("normal", z)):
            for key, (y, v, ptu) in groups.items():
                found = [set(np.nonzero(window_fit(st, y[i:i + W]) < TOL_PT)[0] - i) for i in starts]
                hits += [(seed, kind, key, o) for o in sorted(found[0] & found[1])]
    for seed in range(25):                                        # MATLAB randn (ziggurat), any stream position
        st = R.Stream(seed, n_words=2000).randn(600)
        for key, (y, v, ptu) in groups.items():
            found = [set(np.nonzero(window_fit(st, y[i:i + W]) < TOL_PT)[0] - i) for i in starts]
            hits += [(seed, "matlab randn", key, o) for o in sorted(found[0] & found[1])]
    print(f"searched rand and numpy normals, seeds 0-299, any position of the first 1,000 draws, and MATLAB randn, "
          f"seeds 0-24, any position of the first 600 draws, for runs of {W} consecutive dots on a line "
          f"within {TOL_PT} pt: {len(hits)} hits")
    for h in hits[:10]:
        print("  ", h)


if __name__ == "__main__":
    sys.exit(main())
