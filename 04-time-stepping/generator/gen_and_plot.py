"""Generate the phenomenon package for puzzle 04 (explicit time stepping of the heat
equation in the 01 closed box).

Archived 2026-11-06 after the exercise (goals 1 and 2 done; optional goal 3 done up to
the explicit baseline; two follow-up questions are kept open in the log). This is the
script that produced ../data.csv, ../snapshot.csv and ../phenomenon.png on 2026-11-03
(Windows 11, Python 3.13.12, NumPy 2.4.6, matplotlib 3.10.8), written by Claude in the
coordinator session. Outputs go to ./output/, so a rerun does not overwrite the puzzle
files and can be compared with them.

Removed from this copy: the coordinator's other answer-key checks (the rest of the
optional goal 3, and checks that touch the questions still open in the log). The
answer-key part keeps only what the user has already established in the log. Data
generation and the plot are unchanged.

Run from this folder:  python gen_and_plot.py          (data + checks + plot, ~3 min)
                       python gen_and_plot.py plot     (redraw from output/data.csv and output/snapshot.csv)
answer_key.txt is the stdout of a rerun of this copy on 2026-11-06.
indep_check.py re-implements the setting from the README text alone (no import of this
script) and prints K for six (N, r) pairs and the two exact check values.
"""
import csv
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"
OUT.mkdir(exist_ok=True)

NS = [16, 32, 64, 128]
RS = [0.24, 0.25, 0.251, 0.255, 0.26, 0.27, 0.30, 0.40, 0.50]
THR = 10.0          # a run stops at the first step with max|T| > THR
CAP = 200_000
SNAP = (16, 0.26)   # (N, r) whose field at the stop step goes into snapshot.csv
PLOT_N = 64


# ---------------- the puzzle run ----------------
def A_h(T, h):
    """01's A_h with mirrored ghosts; neighbours added i-1, i+1, j-1, j+1
    (the order of neighbor_sum in the user's 01/02 code)."""
    P = np.pad(T, 1, mode="reflect")
    nb = P[:-2, 1:-1] + P[2:, 1:-1] + P[1:-1, :-2] + P[1:-1, 2:]
    return (4 * T - nb) / (h * h)


def initial(N):
    h = 1.0 / N
    x = np.arange(N + 1) * h
    X, Y = np.meshgrid(x, x, indexing="ij")
    return np.exp(np.cos(np.pi * X) + np.cos(np.pi * Y) - 2.0)


def record(n):
    return n <= 1000 or (n <= 10_000 and n % 10 == 0) or n % 100 == 0


def run(N, r, dtype=np.float64, keep=True, cap=CAP, T0=None):
    h = 1.0 / N
    dt = r * h * h
    T = (initial(N) if T0 is None else T0).astype(dtype)
    rows = []
    for n in range(cap + 1):
        m = float(np.max(np.abs(T)))
        stop = m > THR
        if keep and (record(n) or stop or n == cap):
            rows.append((N, r, n, m))
        if stop:
            return n, rows, T
        if n == cap:
            break
        T = T - dt * A_h(T, h)
    return None, rows, T


# ---------------- answer-key helpers (not part of the package) ----------------
def checker(N):
    i = np.arange(N + 1)
    return np.where((i[:, None] + i[None, :]) % 2 == 0, 1.0, -1.0)


def exact(N, t, kmax=30):
    """T = u(x,t) u(y,t), u = e^{-1} [I0(1) + 2 sum_k Ik(1) e^{-k^2 pi^2 t} cos k pi x]."""
    from scipy.special import iv

    x = np.arange(N + 1) / N
    u = np.full(N + 1, iv(0, 1.0))
    for k in range(1, kmax):
        u += 2 * iv(k, 1.0) * np.exp(-(k * np.pi) ** 2 * t) * np.cos(k * np.pi * x)
    return np.outer(u, u) * np.exp(-2.0)


def main():
    t0 = time.time()
    rows_all, K, snap = [], {}, None
    for r in RS:
        for N in NS:
            k, rows, T = run(N, r)
            rows_all.extend(rows)
            K[(N, r)] = k
            if (N, r) == SNAP:
                snap = T.copy()
            print(f"ran N={N} r={r}: K={k} ({time.time() - t0:.0f}s)", flush=True)

    with open(OUT / "data.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["N", "r", "n", "max_abs_T"])
        for N, r, n, m in rows_all:
            wr.writerow([N, f"{r:g}", n, f"{m:.10e}"])
    with open(OUT / "snapshot.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["i", "j", "T"])
        for i in range(snap.shape[0]):
            for j in range(snap.shape[1]):
                wr.writerow([i, j, f"{snap[i, j]:.10e}"])

    print("\n== stop steps K (first n with max|T| > 10; None = not within 200,000) ==")
    for r in RS:
        print(f"r={r:<6g}: " + ", ".join(f"N={N}: {K[(N, r)]}" for N in NS))

    print("\n== answer key (only what the user established in the log) ==")
    print("cause: T_new = (1 - 4r) T + r * (sum of the 4 neighbours) is a weighted average with nonnegative")
    print("       weights iff r <= 1/4. The checkerboard (-1)^(i+j) is an exact eigenvector of the mirrored-ghost")
    print("       A_h (eigenvalue 8/h^2, walls and corners included), so one step multiplies it by 1 - 8r;")
    print("       |1 - 8r| > 1 for r > 1/4.")
    for N in NS:
        h = 1.0 / N
        s = checker(N)
        dev = float(np.max(np.abs(A_h(s, h) * h * h - 8 * s)))
        print(f"N={N}: max|h^2 A_h s - 8 s| for the checkerboard s = {dev:.1e}")
    print(f"FP32 as in the README (T0 computed in FP64, then cast), N=64 r=0.26: "
          f"K = {run(64, 0.26, np.float32, keep=False)[0]}")
    h = 1.0 / 128
    T = initial(128)
    dt = 0.2 * h * h
    for _ in range(int(round(0.1 / dt))):
        T = T - dt * A_h(T, h)
    print(f"goal 3 explicit baseline N=128 r=0.2, 8192 steps: max|T - T_exact| at t=0.1 = "
          f"{np.max(np.abs(T - exact(128, 0.1))):.3e}")
    ex = exact(2, 0.1)
    print(f"exact check values: T(0,0,0.1) = {ex[0, 0]:.10f}, T(1/2,1/2,0.1) = {ex[1, 1]:.10f}, "
          f"T(1,1,0.1) = {ex[2, 2]:.10f}")

    if "noplot" not in sys.argv[1:]:
        plot(rows_all, K, snap)
    print(f"done in {time.time() - t0:.0f}s")


# ---------------- plot (reference palette: blue ordinal ramp, blue-red diverging) ----------------
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
RAMP = {0.251: "#86b6ef", 0.26: "#3987e5", 0.30: "#1c5cab", 0.50: "#0d366b"}   # blue steps 250/400/550/700
DIVERGING = ["#2a78d6", "#f0efec", "#e34948"]                                   # blue pole, gray midpoint, red pole


def style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
        ax.spines[s].set_linewidth(0.8)
    ax.tick_params(colors=MUTED, labelcolor=INK2, labelsize=9, width=0.8, which="both")


def plot(rows, K, snap):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    plt.rcParams["font.family"] = "DejaVu Sans"
    fig = plt.figure(figsize=(12.5, 5.9), dpi=150, facecolor=SURFACE)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.6, 1.0], left=0.07, right=0.94, top=0.79, bottom=0.15, wspace=0.18)

    ax = fig.add_subplot(gs[0])
    style(ax)
    ax.grid(True, which="major", axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

    pts = [(n, m) for N, r, n, m in rows if N == PLOT_N and r == 0.25 and n >= 1]
    ax.plot([p[0] for p in pts], [p[1] for p in pts], color=MUTED, linewidth=1.3,
            label="r = 0.25: no blow-up")
    top = 0.0
    for r, col in RAMP.items():
        pts = [(n, m) for N, rr, n, m in rows if N == PLOT_N and rr == r and n >= 1]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=col, linewidth=1.5,
                solid_joinstyle="round", solid_capstyle="round", label=f"r = {r:g}")
        n_end, m_end = pts[-1]
        top = max(top, m_end)
        ax.annotate(f"r = {r:g}", (n_end, m_end), xytext=(4, 3), textcoords="offset points",
                    fontsize=8.5, color=INK2, ha="left", va="bottom")
    ax.axhline(THR, color=MUTED, linewidth=0.8, linestyle=(0, (3, 3)))
    ax.text(3.5e5, THR * 0.9, "max|T| = 10: run stops", fontsize=8, color=MUTED, ha="right", va="top")
    ax.axhline(1.0, color=AXIS, linewidth=0.8)
    ax.text(1.15, 1.06, "initial maximum", fontsize=8, color=MUTED, va="bottom")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1, 4e5)
    ax.set_ylim(0.12, top * 2.2)
    ax.yaxis.set_major_locator(FixedLocator([0.2, 0.5, 1, 2, 5, 10, 20]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_xlabel("time step n", fontsize=9.5, color=INK2)
    ax.set_ylabel("max |T| over all nodes", fontsize=9.5, color=INK2)
    ax.set_title(f"N = {PLOT_N}: max |T| after n steps", fontsize=10.5, color=INK, loc="left", pad=8)
    ax.legend(loc="lower left", bbox_to_anchor=(0.005, 0.01), frameon=False, fontsize=8.5, labelcolor=INK2)

    ax2 = fig.add_subplot(gs[1])
    style(ax2)
    N, r = SNAP
    h = 1.0 / N
    vmax = float(np.max(np.abs(snap)))
    cmap = LinearSegmentedColormap.from_list("div", DIVERGING)
    im = ax2.imshow(snap.T, origin="lower", cmap=cmap, vmin=-vmax, vmax=vmax, interpolation="nearest",
                    extent=(-h / 2, 1 + h / 2, -h / 2, 1 + h / 2))
    ax2.set_xlabel("x", fontsize=9.5, color=INK2)
    ax2.set_ylabel("y", fontsize=9.5, color=INK2)
    ax2.set_title(f"N = {N}, r = {r:g}: T at the stop step n = {K[SNAP]:,}", fontsize=10.5, color=INK,
                  loc="left", pad=8)
    cb = fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors=MUTED, labelcolor=INK2, labelsize=8.5, width=0.8)
    cb.set_label("T", fontsize=9.5, color=INK2)

    fig.text(0.07, 0.945, "Explicit time stepping of the heat equation in the 01 closed box",
             fontsize=12.5, color=INK, va="bottom")
    fig.text(0.07, 0.915, "T0 = exp(cos πx + cos πy − 2), insulated walls (01's A_h with mirrored ghosts), FP64. "
             "Each step: T ← T − Δt · A_h T, with Δt = r h².", fontsize=9, color=INK2, va="bottom")
    fig.text(0.07, 0.888, "A run stops at the first step with max|T| > 10; the exact solution stays between "
             "e⁻⁴ and 1.", fontsize=9, color=INK2, va="bottom")
    fig.text(0.07, 0.035, "Left: both axes logarithmic; n = 0 (max|T| = 1) is off the log axis; r = 0.24 (not drawn) "
             "behaves like r = 0.25. Right: one node per cell; colour scale symmetric about 0.",
             fontsize=8.5, color=MUTED, va="bottom")
    fig.text(0.07, 0.012, "Stop steps for all N and r: README table and data.csv.",
             fontsize=8.5, color=MUTED, va="bottom")
    fig.savefig(OUT / "phenomenon.png", facecolor=SURFACE)
    plt.close(fig)


def plot_only():
    rows = []
    with open(OUT / "data.csv", encoding="utf-8") as fh:
        for rec in csv.DictReader(fh):
            rows.append((int(rec["N"]), float(rec["r"]), int(rec["n"]), float(rec["max_abs_T"])))
    K = {}
    for N in NS:
        for r in RS:
            last = [x for x in rows if x[0] == N and x[1] == r][-1]
            K[(N, r)] = last[2] if last[3] > THR else None
    N = SNAP[0]
    snap = np.zeros((N + 1, N + 1))
    with open(OUT / "snapshot.csv", encoding="utf-8") as fh:
        for rec in csv.DictReader(fh):
            snap[int(rec["i"]), int(rec["j"])] = float(rec["T"])
    plot(rows, K, snap)


if __name__ == "__main__":
    if "plot" in sys.argv[1:]:
        plot_only()
    else:
        main()
