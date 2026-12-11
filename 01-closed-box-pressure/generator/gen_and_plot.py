"""Generate the phenomenon package for puzzle 1 (closed-box pressure Poisson).

Archived 2026-10-28 after the puzzle was solved. This is the script that
produced ../data.csv and ../phenomenon.png on 2026-10-27 (Windows 11,
Python 3.13.12, NumPy 2.4.6, matplotlib 3.10.8). The only change on archiving:
outputs now go to ./output/ instead of ./package/, so a rerun does not
overwrite the puzzle files and can be compared with them.

Run from this folder:  python gen_and_plot.py        (data + plot, ~50 s)
                       python gen_and_plot.py plot   (redraw from output/data.csv)
answer_key.txt is the stdout of the original run, including the checks of
the explanation (plateau h^2/3, drift h^4/12, effect of subtracting means).
"""
import csv
import math
import time
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

HERE = Path(__file__).resolve().parent
PKG = HERE / "output"
PKG.mkdir(exist_ok=True)

TOL = 1e-8
CAP = 200_000
NS = [16, 32, 64, 128]


def sample(k):
    return (k <= 1000 and k % 10 == 0) or (k % 100 == 0)


def source(case, X, Y):
    if case == "A":
        return 2.0 * np.pi**2 * np.cos(np.pi * X) * np.cos(np.pi * Y)
    return X**2 + Y**2 - 2.0 / 3.0


def run(N, case, f_shift=0.0, cap=CAP, record=True):
    h = 1.0 / N
    h2 = h * h
    x = np.linspace(0.0, 1.0, N + 1)
    X, Y = np.meshgrid(x, x, indexing="ij")
    f = source(case, X, Y) - f_shift
    P = np.zeros((N + 3, N + 3))  # one mirrored ghost layer on each side
    rows = []
    K = None
    k = 0
    rmax = None
    while True:
        P[0, 1:-1] = P[2, 1:-1]      # p[-1, j]  = p[1, j]
        P[-1, 1:-1] = P[-3, 1:-1]    # p[N+1, j] = p[N-1, j]
        P[1:-1, 0] = P[1:-1, 2]      # p[i, -1]  = p[i, 1]
        P[1:-1, -1] = P[1:-1, -3]    # p[i, N+1] = p[i, N-1]
        p = P[1:-1, 1:-1]
        nb = P[2:, 1:-1] + P[:-2, 1:-1] + P[1:-1, 2:] + P[1:-1, :-2]
        r = f - (4.0 * p - nb) / h2
        rmax = float(np.max(np.abs(r)))
        stop = rmax < TOL
        if record and (sample(k) or stop or k == cap):
            rows.append((case, N, k, rmax, float(p.mean())))
        if stop:
            K = k
            break
        if k == cap:
            break
        P[1:-1, 1:-1] = (nb + h2 * f) / 4.0  # Jacobi: right side built from old values
        k += 1
    return rows, K, rmax


def weights(N):
    w = np.ones(N + 1)
    w[0] = w[-1] = 0.5
    return np.outer(w, w)


def main():
    t0 = time.time()
    all_rows = []
    stops = {}
    finals = {}
    for N in NS:
        for case in ("A", "B"):
            rows, K, rlast = run(N, case)
            all_rows.extend(rows)
            if case == "A":
                stops[N] = K
            else:
                finals[N] = rlast
            print(f"ran {case} N={N}: K={K} last max|r|={rlast:.6e} ({time.time() - t0:.1f}s)")

    with open(PKG / "data.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["case", "N", "k", "max_abs_residual", "mean_p"])
        for case, N, k, rmax, mp in all_rows:
            wr.writerow([case, N, k, f"{rmax:.10e}", f"{mp:.12e}"])

    # ---- hidden checks (answer key, not part of the package) ----
    print("\n== answer key ==")
    for N in NS:
        formula = math.ceil(math.log(TOL / (2 * math.pi**2)) / math.log(math.cos(math.pi / N)))
        print(f"A N={N}: K={stops[N]} vs Dirichlet-sin formula {formula}")
    for N in NS:
        h = 1.0 / N
        tail = [(k, mp) for c, n, k, _, mp in all_rows if c == "B" and n == N and k >= 100_000]
        ks = np.array([t[0] for t in tail], dtype=float)
        ms = np.array([t[1] for t in tail])
        slope = np.polyfit(ks, ms, 1)[0]
        print(f"B N={N}: plateau {finals[N]:.6e} vs h^2/3 {h * h / 3:.6e}; "
              f"mean slope {slope:.6e}/iter vs h^4/12 {h**4 / 12:.6e}")
    N = 32
    h = 1.0 / N
    x = np.linspace(0.0, 1.0, N + 1)
    X, Y = np.meshgrid(x, x, indexing="ij")
    fB = source("B", X, Y)
    W = weights(N)
    wmean = float((W * fB).sum() / W.sum())
    smean = float(fB.mean())
    _, Kw, rw = run(N, "B", f_shift=wmean, record=False)
    _, Ks, rs = run(N, "B", f_shift=smean, cap=60_000, record=False)
    print(f"N=32 weighted mean {wmean:.6e} (h^2/3={h * h / 3:.6e}); simple mean {smean:.6e} (h/3={h / 3:.6e})")
    print(f"N=32 subtract weighted mean: K={Kw} last max|r|={rw:.3e}")
    print(f"N=32 subtract simple mean: K={Ks} last max|r|={rs:.6e} vs |h^2/3-h/3|={abs(h * h / 3 - h / 3):.6e}")

    plot(all_rows, stops)
    print(f"done in {time.time() - t0:.1f}s")


# ---- plot (reference palette: ordinal blue ramp, light surface) ----
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
RAMP = {16: "#86b6ef", 32: "#3987e5", 64: "#1c5cab", 128: "#0d366b"}


def style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
        ax.spines[s].set_linewidth(0.8)
    ax.tick_params(colors=MUTED, labelcolor=INK2, labelsize=9, width=0.8)
    ax.grid(True, which="major", axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def plot(rows, stops):
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig = plt.figure(figsize=(12, 8.2), dpi=150, facecolor=SURFACE)
    gs = GridSpec(2, 4, figure=fig, height_ratios=[1.35, 1.0], hspace=0.5, wspace=0.42,
                  left=0.07, right=0.97, top=0.86, bottom=0.11)
    titles = {
        "A": "Case A:  p = cos πx · cos πy",
        "B": "Case B:  p = (x² + y²)/6 − (x⁴ + y⁴)/12",
    }
    top_axes = {"A": fig.add_subplot(gs[0, 0:2]), "B": fig.add_subplot(gs[0, 2:4])}
    for case, ax in top_axes.items():
        style(ax)
        for N in NS:
            pts = [(k, r) for c, n, k, r, _ in rows if c == case and n == N and k >= 10]
            ks = [t[0] for t in pts]
            rs = [t[1] for t in pts]
            ax.plot(ks, rs, color=RAMP[N], linewidth=1.5, solid_capstyle="round", label=f"N = {N}")
            ax.annotate(f"N={N}", (ks[-1], rs[-1]), xytext=(4, 6 if case == "A" else 0),
                        textcoords="offset points", fontsize=8.5, color=INK2,
                        va="bottom" if case == "A" else "center")
        ax.axhline(TOL, color=MUTED, linewidth=0.8)
        ax.text(12, TOL * 1.6, "tol = 1e-8", fontsize=8.5, color=MUTED, va="bottom")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(10, 6e5)
        ax.set_ylim(1e-9, 1e2)
        ax.set_xlabel("iteration k", fontsize=9.5, color=INK2)
        ax.set_ylabel(r"max |r|,  r = f − $A_h\,p_k$", fontsize=9.5, color=INK2)
        ax.set_title(titles[case], fontsize=11, color=INK, loc="left", pad=8)
    for i, N in enumerate(NS):
        ax = fig.add_subplot(gs[1, i])
        style(ax)
        pts = [(k, m) for c, n, k, _, m in rows if c == "B" and n == N and k >= 100_000]
        ax.plot([t[0] / 1000 for t in pts], [t[1] for t in pts], color=RAMP[N], linewidth=1.5)
        ax.set_title(f"Case B, N = {N}", fontsize=10, color=INK, loc="left", pad=16)
        ax.set_xlabel("iteration k (thousands)", fontsize=9, color=INK2)
        if i == 0:
            ax.set_ylabel("mean of p over all nodes", fontsize=9.5, color=INK2)
        ax.ticklabel_format(axis="y", style="sci", scilimits=(-3, 3), useOffset=True)
        ax.yaxis.get_offset_text().set_fontsize(8)
        ax.yaxis.get_offset_text().set_color(INK2)
        ax.locator_params(axis="y", nbins=4)
    handles, labels = top_axes["A"].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=4, frameon=False, fontsize=9,
               labelcolor=INK2, bbox_to_anchor=(0.97, 0.955))
    fig.text(0.07, 0.945, "Closed unit square: −Δp = f, ∂p/∂n = 0 on all walls; Jacobi from p = 0, FP64",
             fontsize=12.5, color=INK, va="bottom")
    fig.text(0.07, 0.012, "Bottom row: case B only, iterations 100,000 – 200,000; each panel has its own y-axis",
             fontsize=9, color=MUTED, va="bottom")
    fig.savefig(PKG / "phenomenon.png", facecolor=SURFACE)
    plt.close(fig)


def plot_only():
    rows = []
    with open(PKG / "data.csv", encoding="utf-8") as fh:
        for rec in csv.DictReader(fh):
            rows.append((rec["case"], int(rec["N"]), int(rec["k"]),
                         float(rec["max_abs_residual"]), float(rec["mean_p"])))
    plot(rows, None)


if __name__ == "__main__":
    import sys

    if "plot" in sys.argv[1:]:
        plot_only()
    else:
        main()
