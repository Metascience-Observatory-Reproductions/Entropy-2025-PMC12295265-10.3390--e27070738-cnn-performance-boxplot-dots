"""Overlay the generated values on Figure 20 of the article PDF.

Left: the figure as published. Right: the same figure with
  - every dot that replay.py reproduces circled in red,
  - the generated value (MATLAB rng(seed); rand / randn recipe of replay.py) drawn as a cross at the dot's
    own x position and the y position of the generated value,
  - dots that are not reproduced circled in grey (none: all 1,000 are reproduced),
  - each reproduced group labelled with its stream positions and constants.

Also writes close-ups of two groups of panel (b), where the dots are too dense to see the crosses.
Writes overlays/figure_20_overlay.png, overlays/figure_20_zoom_b_bispectrum.png and
overlays/figure_20_zoom_b_stft.png. Needs PyMuPDF, NumPy and matplotlib. Reads compare.csv (written by
replay.py), figure_points.csv (written by extract_points.py) and the PDF in sources/.
"""
import csv
import sys
from pathlib import Path

import fitz
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import replay  # noqa: E402  (constants only; importing does not run the replay)

PDF = HERE / "sources" / "10.3390--e27070738.pdf"
PAGE = 16                      # page 17, 0-based
OUT = HERE / "overlays"
ZOOM = 6                       # render scale (pixels per pt) of the overview
RED = "#d62728"
GREY = "0.55"
PANELS, METHODS = replay.PANELS, replay.METHODS
GEN = "MATLAB rng(seed); rand, randn"


def render(page, clip, zoom):
    pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), clip=clip)
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, pix.n)[..., :3]


def labels():
    """Label of every (panel, method) group, from the recipe in replay.py."""
    out = {}
    for p in range(4):
        b = replay.BISP[p]
        out[(p, 0)] = (f"rand draws 0-9: {b[0][0]:.3f} + {b[0][1]:.3f} u\n"
                       f"10-39: {b[1][0]:.3f} + {b[1][1]:.3f} u\n"
                       f"40-49: {b[2][0]:.3f} + {b[2][1]:.3f} u")
        pos = 0                                       # randn draws follow rand(50), counted from 0
        for m in range(1, 5):
            n = 50 + len(replay.DROP.get((p, m), []))
            mean, sd = replay.MEAN_SD[p][m - 1]
            out[(p, m)] = f"randn draws {pos}-{pos + n - 1}\n{mean:.3f} + {sd:.4f} z"
            pos += n
    return out


def load():
    comp = {(r["Panel"], r["Method"], int(r["Dot"])): r for r in csv.DictReader(open(HERE / "compare.csv"))}
    d = []
    for r in csv.DictReader(open(HERE / "figure_points.csv")):
        c = comp.get((r["Panel"], r["Method"], int(r["Dot"])))
        d.append({"panel": replay.PANELS.index(r["Panel"]), "method": replay.METHODS.index(r["Method"]),
                  "x": float(r["x_pt"]), "y": float(r["y_pt"]), "value": float(r["Value"]),
                  "generated": float(c["generated"]) if c else None,
                  "diff": float(c["published"]) - float(c["generated"]) if c else None,
                  "ok": bool(c) and abs(float(c["diff_pt"])) <= replay.TOL_PT})
    # y position (pt) of the generated value: value is linear in y_pt within a panel
    for p in range(4):
        pr = [r for r in d if r["panel"] == p]
        a, b = np.polyfit([r["value"] for r in pr], [r["y"] for r in pr], 1)      # y_pt = a * value + b
        for r in pr:
            r["y_gen"] = a * r["generated"] + b if r["generated"] is not None else None
    return d


def xy(rows, k="y"):
    return [r["x"] for r in rows], [r[k] for r in rows]


def main():
    OUT.mkdir(exist_ok=True)
    d = load()
    lab = labels()
    doc = fitz.open(PDF)
    page = doc[PAGE]
    sim = [r for r in d if r["ok"]]
    other = [r for r in d if not r["ok"]]
    if not sim:
        raise SystemExit("no reproduced dots")
    worst = max(sim, key=lambda r: abs(r["diff"]))

    # ---- overview of the whole figure (four panels, titles, axes, tick labels)
    clip = fitz.Rect(168, 66, 545, 387)
    img = render(page, clip, ZOOM)
    dpi = 150
    w_in = clip.width * ZOOM / dpi
    h_in = clip.height * ZOOM / dpi
    mpl_per_pt = w_in * 72 / clip.width                    # matplotlib points per page point
    fig, axes = plt.subplots(1, 2, figsize=(2 * w_in + 0.3, h_in + 0.8), dpi=dpi)
    for ax in axes:
        ax.imshow(img, extent=[clip.x0, clip.x1, clip.y1, clip.y0], interpolation="lanczos")
        ax.set_xlim(clip.x0, clip.x1)
        ax.set_ylim(clip.y1, clip.y0)
        ax.axis("off")
    axes[0].set_title("Figure 20 as published", fontsize=16)
    axes[1].set_title(f"Figure 20: {len(sim)} of {len(d)} dots reproduced by {GEN} "
                      f"(seeds {', '.join(str(s) for s in replay.SEED)})", fontsize=16)
    ax = axes[1]
    ring = (1.5 * mpl_per_pt) ** 2                         # ring of 1.5 pt diameter on the page
    cross = (1.2 * mpl_per_pt) ** 2
    if other:
        ax.scatter(*xy(other), s=ring, facecolors="none", edgecolors=GREY, linewidths=0.6)
    ax.scatter(*xy(sim), s=ring, facecolors="none", edgecolors=RED, linewidths=0.6)
    ax.scatter(*xy(sim, "y_gen"), s=cross, marker="+", color="black", linewidths=0.5)
    for (p, m), text in lab.items():
        grp = [r for r in sim if (r["panel"], r["method"]) == (p, m)]
        if not grp:
            continue
        left = m == 0                                      # keep the wide Bispectrum label off the y axis
        ax.annotate(text, (min(r["x"] for r in grp) - 5 if left else np.mean([r["x"] for r in grp]),
                           min(r["y"] for r in grp) - 3.5),
                    ha="left" if left else "center", va="bottom", fontsize=6.5, color=RED, linespacing=1.15,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec=RED, lw=0.4, alpha=0.9))
    handles = [
        Line2D([], [], ls="", marker="o", mfc="none", mec=RED, label="published dot, reproduced"),
        Line2D([], [], ls="", marker="+", color="black", label="generated value"),
        Line2D([], [], ls="", marker="o", mfc="none", mec=GREY, label="published dot, not reproduced"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=13, frameon=False)
    scale = abs(np.polyfit([r["value"] for r in d if r["panel"] == worst["panel"]],
                           [r["y"] for r in d if r["panel"] == worst["panel"]], 1)[0])
    fig.text(0.5, 0.058, f"largest |published - generated| in this figure: {abs(worst['diff']):.1e} axis units "
                         f"({abs(worst['diff']) * scale:.3f} pt)", ha="center", fontsize=12, color="0.3")
    fig.subplots_adjust(left=0.005, right=0.995, top=0.925, bottom=0.095, wspace=0.02)
    fig.savefig(OUT / "figure_20_overlay.png")
    plt.close(fig)

    # ---- close-ups of two groups of panel (b)
    for p, m, name in [(1, 0, "b_bispectrum"), (1, 1, "b_stft")]:
        grp = [r for r in d if (r["panel"], r["method"]) == (p, m)]
        gs = [r for r in grp if r["ok"]]
        cx, cy = xy(grp)
        gy = [r["y_gen"] for r in gs] + cy
        zc = fitz.Rect(min(cx) - 3, min(gy) - 3, max(cx) + 3, max(gy) + 3)
        zz = 60
        zimg = render(page, zc, zz)
        fz, axz = plt.subplots(figsize=(6, 6 * zc.height / zc.width + 0.9), dpi=170)
        axz.imshow(zimg, extent=[zc.x0, zc.x1, zc.y1, zc.y0], interpolation="lanczos")
        k = 6 * 72 / zc.width                              # matplotlib points per page point
        axz.scatter(*xy([r for r in grp if not r["ok"]]), s=(1.6 * k) ** 2, facecolors="none", edgecolors=GREY, linewidths=0.8)
        axz.scatter(*xy(gs), s=(1.6 * k) ** 2, facecolors="none", edgecolors=RED, linewidths=0.8)
        axz.scatter(*xy(gs, "y_gen"), s=(1.1 * k) ** 2, marker="+", color="black", linewidths=0.8)
        axz.set_xlim(zc.x0, zc.x1)
        axz.set_ylim(zc.y1, zc.y0)
        axz.axis("off")
        axz.set_title(f"Figure 20{PANELS[p][:3]} {METHODS[m]} (close-up): {len(gs)} of {len(grp)} dots reproduced\n"
                      f"red ring = published dot, black + = generated value\n" + lab[(p, m)].replace("\n", ", "),
                      fontsize=8)
        fz.tight_layout()
        fz.savefig(OUT / f"figure_20_zoom_{name}.png")
        plt.close(fz)
    print("wrote", sorted(p.name for p in OUT.glob("*.png")))


if __name__ == "__main__":
    main()
