"""Generate the phenomenon package for puzzle 03 (CG on the 01 closed box).

Archived 2026-11-03 after the exercise (goal 1, the first question of goal 2 and
goal 3 done; the second question of goal 2 and two follow-up questions are kept
open in the log). This is the script that produced ../data.csv and
../phenomenon.png on 2026-10-31 (Windows 11, Python 3.13.12, NumPy 2.4.6,
matplotlib 3.10.8), written by Claude in the coordinator session. Outputs go to
./output/, so a rerun does not overwrite the puzzle files and can be compared
with them.

Removed from this copy: the coordinator's other answer-key checks (further
contrasts and watch items). The answer-key part keeps only what the user has
already established in the log: the cause and the weighted-inner-product fix.
Data generation and the plot are unchanged.

Run from this folder:  python gen_and_plot.py          (data + checks + plot, ~2 min)
                       python gen_and_plot.py plot     (redraw from output/data.csv)
answer_key.txt is the stdout of a rerun of this copy on 2026-11-03.
indep_check.py re-implements the setting from the README text alone (variants c
and d, no import of this script) and prints K and max|r_10| for N = 16, 64, 128.
"""
import csv
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"
OUT.mkdir(exist_ok=True)

TOL = 1e-8
CAP = 200_000
NS = [16, 32, 64, 128]
# variant: (order in which the four neighbours are added, inner-product implementation)
VARIANTS = {"a": ("ip", "sum"), "b": ("ip", "blas"), "c": ("im", "sum"), "d": ("im", "blas")}
JACOBI_01 = {16: 1887, 32: 7555, 64: 30228, 128: 120920}   # fixed-B Jacobi stop counts, 01 log


# ---------------- problem: 01's fixed B ----------------
def nodes(N):
    x = np.linspace(0.0, 1.0, N + 1)
    return np.meshgrid(x, x, indexing="ij")


def rhs(N, case="B_fixed"):
    h = 1.0 / N
    X, Y = nodes(N)
    if case == "A":
        return 2 * math.pi**2 * np.cos(math.pi * X) * np.cos(math.pi * Y)
    f = X**2 + Y**2 - 2.0 / 3.0
    return f if case == "B" else f - h * h / 3.0


def make_A(order):
    """01's A_h with mirrored ghosts; only the order of the neighbour additions differs."""
    def A(p, h):
        P = np.pad(p, 1, mode="reflect")
        if order == "ip":    # i+1, i-1, j+1, j-1
            nb = P[2:, 1:-1] + P[:-2, 1:-1] + P[1:-1, 2:] + P[1:-1, :-2]
        else:                # i-1, i+1, j-1, j+1 (the order of neighbor_sum in the user's 01/02 code)
            nb = P[:-2, 1:-1] + P[2:, 1:-1] + P[1:-1, :-2] + P[1:-1, 2:]
        return (4.0 * p - nb) / (h * h)
    return A


def dot_sum(a, b):
    return float(np.sum(a * b))


def dot_blas(a, b):
    return float(a.ravel() @ b.ravel())


def record(k):
    return k <= 1000 or k % 100 == 0


# ---------------- the puzzle run: plain CG as written in the README ----------------
def cg(N, variant, tol=TOL, cap=CAP, keep=True):
    order, dname = VARIANTS[variant]
    A = make_A(order)
    dot = dot_sum if dname == "sum" else dot_blas
    h = 1.0 / N
    f = rhs(N)
    x = np.zeros_like(f)
    r = f.copy()
    p = r.copy()
    rr = dot(r, r)
    rows = []
    k = 0
    while True:
        rmax = float(np.max(np.abs(r)))
        stop = rmax < tol
        if keep and (record(k) or stop or k == cap):
            rows.append((variant, N, k, rmax))
        if stop or k == cap:
            break
        q = A(p, h)
        alpha = rr / dot(p, q)
        x += alpha * p
        r -= alpha * q
        rr_new = dot(r, r)
        p = r + (rr_new / rr) * p
        rr = rr_new
        k += 1
    return rows, (k if stop else None), rmax, x


# ---------------- answer-key helpers (not part of the package) ----------------
def weights(N):
    w = np.ones(N + 1)
    w[0] = w[-1] = 0.5
    return np.outer(w, w)


def cg_generic(apply, b, dot, tol=TOL, cap=CAP):
    x = np.zeros_like(b)
    r = b.copy()
    p = r.copy()
    rr = dot(r, r)
    k = 0
    res = float(np.max(np.abs(r)))
    hist = [res]
    while res >= tol and k < cap:
        Ap = apply(p)
        a = rr / dot(p, Ap)
        x += a * p
        r -= a * Ap
        rn = dot(r, r)
        p = r + (rn / rr) * p
        rr = rn
        k += 1
        res = float(np.max(np.abs(r)))
        hist.append(res)
    return (k if res < tol else None), res, x, hist


def main():
    t0 = time.time()
    rows_all = []
    summary = {}
    at10 = {}
    for N in NS:
        for v in VARIANTS:
            rows, K, rlast, _ = cg(N, v)
            rows_all.extend(rows)
            summary[(v, N)] = (K, rlast)
            at10[(v, N)] = next(r for vv, n, k, r in rows if k == 10)
            print(f"ran {v} N={N}: K={K} last max|r|={rlast:.3e} max|r_10|={at10[(v, N)]:.7e} "
                  f"({time.time() - t0:.0f}s)", flush=True)

    with open(OUT / "data.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["variant", "N", "k", "max_abs_residual"])
        for v, N, k, r in rows_all:
            wr.writerow([v, N, k, f"{r:.10e}"])

    print("\n== answer key ==")
    print("cause: A_h (mirrored ghosts) is NOT symmetric in the plain inner product: boundary rows have")
    print("       coefficient 2 on the mirrored neighbour. It is self-adjoint in the trapezoid-weighted inner")
    print("       product (weights 1, 1/2, 1/4 = 01's left null vector). Plain CG assumes symmetry.")
    for N in NS:
        hist_a = {k: r for v, n, k, r in rows_all if v == "a" and n == N and k <= 1000}
        hist_c = {k: r for v, n, k, r in rows_all if v == "c" and n == N and k <= 1000}
        split = next((k for k in sorted(hist_a) if k in hist_c
                      and abs(hist_a[k] - hist_c[k]) > 1e-6 * hist_a[k]), None)
        print(f"N={N}: plain-CG K a/b/c/d = " + ", ".join(str(summary[(v, N)][0]) for v in VARIANTS)
              + f"; a vs c first differ (rel > 1e-6) at k={split}")
    for N in NS:
        h = 1.0 / N
        b = rhs(N)
        Wn = weights(N)
        A = make_A("ip")
        Kw, _, xw, _ = cg_generic(lambda p: A(p, h), b, lambda u, v: float(np.sum(Wn * u * v)))
        X, Y = nodes(N)
        ex = (X**2 + Y**2) / 6 - (X**4 + Y**4) / 12
        err = float(np.max(np.abs((xw - xw.mean()) - (ex - ex.mean()))))
        print(f"N={N}: FIX weighted inner product K={Kw} (max error mod means {err:.6e})", flush=True)
    N = 16
    h = 1.0 / N
    rng = np.random.default_rng(0)
    xa = rng.standard_normal((N + 1, N + 1))
    ya = rng.standard_normal((N + 1, N + 1))
    A = make_A("ip")
    Wn = weights(N)
    print(f"symmetry N=16 random x,y: <x,Ay>-<Ax,y> plain {np.sum(xa * A(ya, h)) - np.sum(A(xa, h) * ya):.4e}, "
          f"weighted {np.sum(Wn * xa * A(ya, h)) - np.sum(Wn * A(xa, h) * ya):.2e}")

    if "noplot" not in sys.argv[1:]:
        plot(rows_all, summary)
    print(f"done in {time.time() - t0:.0f}s")


# ---------------- plot (reference palette: categorical slots 1-2, light surface) ----------------
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
COL = {"a": "#2a78d6", "c": "#eb6834"}


def style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
        ax.spines[s].set_linewidth(0.8)
    ax.tick_params(colors=MUTED, labelcolor=INK2, labelsize=9, width=0.8, which="both")
    ax.grid(True, which="major", axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def stop_text(summary, N):
    ka, kc = summary[("a", N)][0], summary[("c", N)][0]
    if ka is None and kc is None:
        return f"a, c: no stop by {CAP:,}"
    fmt = lambda k: "no stop" if k is None else f"K = {k:,}"
    return f"a: {fmt(ka)}    c: {fmt(kc)}"


def plot(rows, summary):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.6), dpi=150, facecolor=SURFACE, sharex=True, sharey=True)
    fig.subplots_adjust(left=0.08, right=0.97, top=0.81, bottom=0.11, hspace=0.30, wspace=0.07)
    labels = {"a": "a: neighbours added i+1, i−1, j+1, j−1",
              "c": "c: neighbours added i−1, i+1, j−1, j+1"}
    for ax, N in zip(axes.flat, NS):
        style(ax)
        for v in ("a", "c"):
            pts = [(k, r) for vv, n, k, r in rows if vv == v and n == N and k >= 1]
            ax.plot([p[0] for p in pts], [p[1] for p in pts], color=COL[v], linewidth=1.0,
                    solid_joinstyle="round", solid_capstyle="round", label=labels[v])
        ax.axhline(TOL, color=MUTED, linewidth=0.8)
        ax.axvline(JACOBI_01[N], color=MUTED, linewidth=0.8)
        ax.text(JACOBI_01[N] / 1.15, 2.5e1, f"Jacobi (01): {JACOBI_01[N]:,}", fontsize=8, color=MUTED,
                ha="right", va="center")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(1, 4e5)
        ax.set_ylim(1e-9, 1e2)
        ax.set_title(f"N = {N}", fontsize=10.5, color=INK, loc="left", pad=8)
        ax.text(0.02, 0.025, stop_text(summary, N), transform=ax.transAxes, ha="left", va="bottom",
                fontsize=8.5, color=INK2)
    for ax in axes[1]:
        ax.set_xlabel("CG iteration k", fontsize=9.5, color=INK2)
    for ax in axes[:, 0]:
        ax.set_ylabel("max |r_k| over all nodes", fontsize=9.5, color=INK2)
    axes[0, 0].text(1.3, TOL * 1.8, "tol = 1e-8", fontsize=8, color=MUTED, va="bottom")
    handles, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, lab, loc="upper right", ncol=2, frameon=False, fontsize=9, labelcolor=INK2,
               bbox_to_anchor=(0.97, 0.885))
    fig.text(0.08, 0.950, "CG on the 01 closed box (fixed B):  residual history",
             fontsize=12.5, color=INK, va="bottom")
    fig.text(0.08, 0.925, "CG as written in the README, x0 = 0, FP64, stop at max|r| < 1e-8, cap 200,000.",
             fontsize=9, color=INK2, va="bottom")
    fig.text(0.08, 0.905, "Inner product np.sum(u*v) in both runs; a and c differ only in the order "
             "the four neighbours are added.", fontsize=9, color=INK2, va="bottom")
    fig.text(0.08, 0.015, "Both axes logarithmic and shared; k = 0 (max|r| = 1.33) is off the log axis. "
             "Vertical line: Jacobi stop count for the same problem (01 log). Variants b and d: see data.csv.",
             fontsize=8.5, color=MUTED, va="bottom")
    fig.savefig(OUT / "phenomenon.png", facecolor=SURFACE)
    plt.close(fig)


def plot_only():
    rows = []
    with open(OUT / "data.csv", encoding="utf-8") as fh:
        for rec in csv.DictReader(fh):
            rows.append((rec["variant"], int(rec["N"]), int(rec["k"]), float(rec["max_abs_residual"])))
    summary = {}
    for v in VARIANTS:
        for N in NS:
            last = [r for r in rows if r[0] == v and r[1] == N][-1]
            summary[(v, N)] = ((last[2] if last[3] < TOL else None), last[3])
    plot(rows, summary)


if __name__ == "__main__":
    if "plot" in sys.argv[1:]:
        plot_only()
    else:
        main()
