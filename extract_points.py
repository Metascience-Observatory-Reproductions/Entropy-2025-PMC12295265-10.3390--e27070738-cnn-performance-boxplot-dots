"""Read the plotted dots of Figure 20 (page 17 of the article PDF) and write figure_points.csv.

Optional step: figure_points.csv is committed, so replay.py and checks.py do not need the PDF or
PyMuPDF.  To redo it:

    pip install pymupdf
    python extract_points.py            # reads sources/10.3390--e27070738.pdf

Figure 20 is a MATLAB export: four box-plot panels (a) Accuracy, (b) Precision, (c) Recall, (d) F1,
each with five methods (Bispectrum, STFT, CWT, SDP, Imposed Method) and 50 dots per method.  Each dot
is a small filled circle drawn as vector graphics (the boxes, filled rectangles 8.8 pt wide, go to figure_boxes.csv); the five methods have five fill colours, and the
dots of one colour are stored in the order panel (a), (b), (c), (d) and, inside a panel, in dot order.
The script takes each circle's centre and converts its page y coordinate (points, from the top of
the page) to axis units with the major tick marks of the panel's y axis (1.00, 0.95, 0.90, ...).
"""

import csv
import sys
from pathlib import Path

import fitz  # PyMuPDF
import numpy as np

HERE = Path(__file__).resolve().parent
PDF = HERE / "sources" / "10.3390--e27070738.pdf"
PAGE = 16                       # page 17, 0-based
METHODS = ["Bispectrum", "STFT", "CWT", "SDP", "Imposed Method"]     # fill colour order (left to right)
PANELS = [("(a) Accuracy", "L", 0), ("(b) Precision", "R", 0), ("(c) Recall", "L", 1), ("(d) F1", "R", 1)]
TICK_LEN = 2.283                # major tick marks of the y axes, in points
LEFT_X, RIGHT_X = (192.0, 195.5), (390.0, 393.0)    # x range of the left ticks of the left and right panels


def main():
    page = fitz.open(PDF)[PAGE]
    dots = {}
    ticks, boxes = [], []
    for d in page.get_drawings():
        r = d["rect"]
        if d.get("fill") and len(d["items"]) == 4 and abs(r.width - 0.89) < 0.02 and abs(r.height - 0.89) < 0.02:
            dots.setdefault(tuple(round(c, 3) for c in d["fill"]), []).append(((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2))
        elif d.get("fill") and 8.5 < r.width < 9.2 and r.height > 1 and len(d["items"]) == 6 and r.y0 < 400:
            boxes.append((r.x0, r.y0, r.y1))                                  # the box of a box plot (IQR)
        elif (len(d["items"]) == 1 and abs(r.width - TICK_LEN) < 0.02 and r.height < 0.1
              and d.get("color") == (0.0, 0.0, 0.0)):
            ticks.append((r.x0, r.y0))
    assert len(dots) == 5 and all(len(v) == 200 for v in dots.values()), "unexpected dot layout"
    colours = sorted(dots, key=lambda c: min(x for x, _ in dots[c]))       # left to right = METHODS order
    rows, brows = [], []
    for panel, side, half in PANELS:
        xr = LEFT_X if side == "L" else RIGHT_X
        ys = sorted(y for x, y in ticks if xr[0] < x < xr[1])
        ys = [y for y in ys if (y < 230) == (half == 0)]                    # top row of panels or bottom row
        values = [1.00 - 0.05 * i for i in range(len(ys))]                  # top tick is 1.00 in every panel
        slope, icpt = np.polyfit(ys, values, 1)                             # value = icpt + slope * y
        pb = sorted(b for b in boxes if (b[0] < 360) == (side == "L") and (b[1] < 230) == (half == 0))
        assert len(pb) == 5, "expected five boxes per panel"
        for m, (bx, top, bot) in zip(METHODS, pb):
            brows.append([panel, m, f"{top:.4f}", f"{bot:.4f}", f"{icpt + slope * top:.6f}", f"{icpt + slope * bot:.6f}"])
        for m, col in zip(METHODS, colours):
            pts = [(x, y) for x, y in dots[col] if (x < 395) == (side == "L")]
            pts = pts[:50] if half == 0 else pts[50:]
            assert len(pts) == 50
            for k, (x, y) in enumerate(pts, 1):
                rows.append([panel, m, k, f"{x:.4f}", f"{y:.4f}", f"{icpt + slope * y:.6f}"])
    with open(HERE / "figure_points.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Panel", "Method", "Dot", "x_pt", "y_pt", "Value"])
        w.writerows(rows)
    with open(HERE / "figure_boxes.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Panel", "Method", "box_top_y_pt", "box_bottom_y_pt", "box_upper_value", "box_lower_value"])
        w.writerows(brows)
    print(f"{len(rows)} dots written to figure_points.csv, {len(brows)} boxes to figure_boxes.csv")


if __name__ == "__main__":
    sys.exit(main())
