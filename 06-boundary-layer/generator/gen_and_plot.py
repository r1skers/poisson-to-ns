"""Generate the phenomenon package for puzzle 06 (steady 1D advection-diffusion boundary layer,
central vs upwind three-point schemes).

Archived 2026-11-19 after the exercise (goals 1, 2 and the optional goal 3 done). This copy
reproduces ../data.csv and ../phenomenon.png from 2026-11-09 byte for byte (Windows 11,
Python 3.13.12, NumPy 2.4.6, matplotlib 3.10.8); it was rebuilt from the coordinator
session's record after the original scratch copy was deleted by a temp-folder cleanup,
and the rerun was compared with the puzzle files. Written by Claude in the coordinator
session. Outputs go to ./output/, so a rerun does not overwrite the puzzle files.

The answer-key part keeps only what the user has already established in the log. Data
generation and the plot are unchanged.

Run from this folder:  python gen_and_plot.py          (data + checks + plot, a few seconds)
                       python gen_and_plot.py plot     (redraw from output/data.csv)
answer_key.txt is the stdout of a rerun of this copy on 2026-11-19.
indep_check.py re-implements the setting from the README text alone (a different assembly
that keeps the two boundary nodes in the system) and prints errors and minimum values.
"""
import csv
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"
OUT.mkdir(exist_ok=True)

EPS = 0.01
NS = [10, 20, 40, 50, 80, 160, 320, 640]
SCHEMES = ["central", "upwind"]
PLOT_N = 20


def exact(x, eps=EPS):
    return (np.exp((x - 1) / eps) - math.exp(-1 / eps)) / (1 - math.exp(-1 / eps))


def coefficients(N, eps, scheme):
    """Row j (interior node): lo*u[j-1] + di*u[j] + up*u[j+1] = 0."""
    h = 1.0 / N
    if scheme == "central":
        return -eps / h**2 - 1 / (2 * h), 2 * eps / h**2, -eps / h**2 + 1 / (2 * h)
    if scheme == "upwind":
        return -eps / h**2 - 1 / h, 2 * eps / h**2 + 1 / h, -eps / h**2
    if scheme == "fitted":   # answer key only: exponential fitting
        ee = (h / 2) / math.tanh(h / (2 * eps))
        return -ee / h**2 - 1 / (2 * h), 2 * ee / h**2, -ee / h**2 + 1 / (2 * h)
    raise ValueError(scheme)


def solve(N, scheme, eps=EPS):
    lo, di, up = coefficients(N, eps, scheme)
    n = N - 1
    A = np.zeros((n, n))
    for i in range(n):
        A[i, i] = di
        if i > 0:
            A[i, i - 1] = lo
        if i < n - 1:
            A[i, i + 1] = up
    b = np.zeros(n)
    b[-1] = -up * 1.0          # u_N = 1 moved to the right-hand side; u_0 = 0 adds nothing
    u = np.concatenate([[0.0], np.linalg.solve(A, b), [1.0]])
    return np.arange(N + 1) / N, u


def main():
    rows, err, umin = [], {}, {}
    for s in SCHEMES:
        for N in NS:
            x, u = solve(N, s)
            ue = exact(x)
            err[(s, N)] = float(np.max(np.abs(u - ue)))
            umin[(s, N)] = float(u.min())
            for j in range(N + 1):
                rows.append((s, N, j, x[j], u[j], ue[j]))
    with open(OUT / "data.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["scheme", "N", "j", "x", "u", "u_exact"])
        for s, N, j, xx, u, ue in rows:
            wr.writerow([s, N, j, f"{xx:.10g}", f"{u:.10e}", f"{ue:.10e}"])

    print("== eps = 0.01: max nodal error and min u ==")
    for N in NS:
        print(f"N={N:<4}: central err {err[('central', N)]:.3e} min {umin[('central', N)]:.3e} | "
              f"upwind err {err[('upwind', N)]:.3e} min {umin[('upwind', N)]:.3e}")
    x, u = solve(50, "central")
    print(f"N=50 central: u[0:5] = {u[:5]}, u[-3:] = {u[-3:]}")

    print("\n== answer key (only what the user established in the log) ==")
    print("central, P = h/(2 eps): u_j = (1+P)/2 u_{j-1} + (1-P)/2 u_{j+1}: weights nonnegative iff P <= 1.")
    print("  Discrete solution u_j = (r^j - 1)/(r^N - 1), r = (1+P)/(1-P); exact needs r = e^{2P}.")
    print("  P > 1 -> r < 0 -> alternating (sawtooth), undershoot u_{N-1} ~ 1/r. P = 1 -> the u_{j+1} weight")
    print("  is 0 -> u_j = u_{j-1} = ... = 0, then u_N = 1.")
    for N in (10, 20, 40):
        P = 1 / N / (2 * EPS)
        r = (1 + P) / (1 - P)
        x, u = solve(N, "central")
        cf = (r ** np.arange(N + 1) - 1) / (r ** N - 1)
        print(f"  N={N}: P={P}, r={r:.4f}, max|solve - closed form| = {np.max(np.abs(u - cf)):.1e}, u_(N-1) = {u[-2]:.4f}")
    print("upwind = central with eps + h/2 (first difference = central difference - (h/2) second difference):")
    print("  numerical diffusion h/2; r = 1 + 2P > 0 always -> monotone; layer too thick at coarse N; error O(h).")
    for N in (10, 40, 160):
        h = 1 / N
        _, uu = solve(N, "upwind")
        _, uc = solve(N, "central", EPS + h / 2)
        print(f"  N={N}: max|upwind - central(eps + h/2)| = {np.max(np.abs(uu - uc)):.1e}")
    print("prediction, eps = 0.001: no negative values iff P <= 1 iff h <= 2 eps iff N >= 500.")
    for N in (499, 500, 501):
        x, u = solve(N, "central", 0.001)
        print(f"  N={N}: min u = {u.min():.3e}, monotone {bool(np.all(np.diff(u) >= 0))}")
    print("goal 3: a three-point scheme with r = e^{h/eps} (-r u_{j-1} + (r+1) u_j - u_{j+1} = 0, the user's form;")
    print("  equivalently eps_eff = (h/2) coth(P) with a central first difference) gives exact nodal values.")
    for N in (10, 20, 40):
        x, u = solve(N, "fitted")
        print(f"  N={N}: fitted max nodal error {np.max(np.abs(u - exact(x))):.1e}")

    if "noplot" not in sys.argv[1:]:
        plot(rows, err)


# ---------------- plot (reference palette: categorical slots 1-2, muted gray for the exact solution) ----------------
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
COL = {"central": "#2a78d6", "upwind": "#eb6834"}
LABEL = {"central": "central", "upwind": "upwind"}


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


def plot(rows, err):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

    plt.rcParams["font.family"] = "DejaVu Sans"
    fig = plt.figure(figsize=(12.5, 5.6), dpi=150, facecolor=SURFACE)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.3, 1.0], left=0.07, right=0.95, top=0.78, bottom=0.16, wspace=0.22)

    ax = fig.add_subplot(gs[0])
    style(ax)
    xf = np.linspace(0.5, 1.0, 1001)
    ax.plot(xf, exact(xf), color=MUTED, linewidth=1.6, label="exact")
    for s in SCHEMES:
        pts = [(xx, u) for ss, N, j, xx, u, ue in rows if ss == s and N == PLOT_N and xx >= 0.5 - 1e-12]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=COL[s], linewidth=1.4, marker="o", markersize=5,
                label=f"{LABEL[s]}, N = {PLOT_N}")
    ax.axhline(0.0, color=AXIS, linewidth=0.8)
    ax.set_xlim(0.5, 1.0)
    ax.set_ylim(-0.55, 1.08)
    ax.set_xlabel("x", fontsize=9.5, color=INK2)
    ax.set_ylabel("u", fontsize=9.5, color=INK2)
    ax.set_title(f"N = {PLOT_N}: nodal solutions near the right end", fontsize=10.5, color=INK, loc="left", pad=8)
    ax.legend(loc="upper left", frameon=False, fontsize=8.5, labelcolor=INK2)

    ax2 = fig.add_subplot(gs[1])
    style(ax2)
    for s in SCHEMES:
        ys = [err[(s, N)] for N in NS]
        ax2.plot(NS, ys, color=COL[s], linewidth=1.5, marker="o", markersize=5, label=LABEL[s])
        ax2.annotate(LABEL[s], (NS[-1], ys[-1]), xytext=(7, 0), textcoords="offset points", fontsize=8.5,
                     color=INK2, ha="left", va="center")
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.xaxis.set_major_locator(FixedLocator(NS))
    ax2.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax2.xaxis.set_minor_locator(NullLocator())
    ax2.yaxis.set_major_locator(FixedLocator([1e-3, 1e-2, 1e-1, 1]))
    ax2.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax2.yaxis.set_minor_locator(NullLocator())
    ax2.set_xlim(8, 900)
    ax2.set_ylim(4e-4, 1.2)
    ax2.set_xlabel("N (cells)", fontsize=9.5, color=INK2)
    ax2.set_ylabel("max nodal error |u_j − u(x_j)|", fontsize=9.5, color=INK2)
    ax2.set_title("Max nodal error vs N", fontsize=10.5, color=INK, loc="left", pad=8)

    fig.text(0.07, 0.945, "Steady advection–diffusion: a boundary layer on coarse grids", fontsize=12.5, color=INK,
             va="bottom")
    fig.text(0.07, 0.915, "−ε u'' + u' = 0 on [0, 1], u(0) = 0, u(1) = 1, ε = 0.01; three-point schemes on N cells, "
             "nodes x_j = j/N; FP64 direct solve.", fontsize=9, color=INK2, va="bottom")
    fig.text(0.07, 0.888, "Exact: u = (e^((x−1)/ε) − e^(−1/ε)) / (1 − e^(−1/ε)), between 0 and 1; "
             "a layer of thickness ~ε at x = 1.", fontsize=9, color=INK2, va="bottom")
    fig.text(0.07, 0.03, "Left: x from 0.5 to 1 (all three are ~0 further left). Right: both axes logarithmic; "
             "values in the README table and data.csv.", fontsize=8.5, color=MUTED, va="bottom")
    fig.savefig(OUT / "phenomenon.png", facecolor=SURFACE)
    plt.close(fig)


def plot_only():
    rows, err = [], {}
    with open(OUT / "data.csv", encoding="utf-8") as fh:
        for rec in csv.DictReader(fh):
            rows.append((rec["scheme"], int(rec["N"]), int(rec["j"]), float(rec["x"]), float(rec["u"]),
                         float(rec["u_exact"])))
    for s in SCHEMES:
        for N in NS:
            err[(s, N)] = max(abs(r[4] - r[5]) for r in rows if r[0] == s and r[1] == N)
    plot(rows, err)


if __name__ == "__main__":
    if "plot" in sys.argv[1:]:
        plot_only()
    else:
        main()
