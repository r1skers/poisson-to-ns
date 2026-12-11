"""Generate the phenomenon package for puzzle 05 (first-order upwind advection of a pulse
around a periodic ring).

Archived 2026-11-19 (goal 2 and the optional goal 3 done; in goal 1 the three nu = 1.05
stop steps were not yet reproduced with the user's code). This is the script that
produced ../data.csv and ../phenomenon.png on 2026-11-06 (Windows 11, Python 3.13.12,
NumPy 2.4.6, matplotlib 3.10.8), written by Claude in the coordinator session. Outputs
go to ./output/, so a rerun does not overwrite the puzzle files and can be compared with
them.

Removed from this copy: the coordinator's other answer-key checks (another way to do
goal 3 and points the user has not met). The answer-key part keeps only what the user
has already established in the log. Data generation and the plot are unchanged.

Run from this folder:  python gen_and_plot.py          (data + checks + plot, under a minute)
                       python gen_and_plot.py plot     (redraw from output/data.csv)
answer_key.txt is the stdout of a rerun of this copy on 2026-11-19.
indep_check.py re-implements the setting from the README text alone (no import of this
script) and prints peaks, max|u - u0| and the three nu = 1.05 stop steps.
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

SIG = 0.05
NS = [64, 128, 256, 512]
NUS = [1.0, 0.8, 0.5, 0.2, 0.1]
NU_BIG = 1.05
THR = 10.0
CAP = 200_000
PLOT_N = 128


# ---------------- the puzzle run ----------------
def initial(N):
    h = 1.0 / N
    x = np.arange(N) * h
    return x, np.exp(-(x - 0.5) ** 2 / (2 * 0.05 ** 2))


def one_revolution(N, nu):
    x, u0 = initial(N)
    u = u0.copy()
    M = round(N / nu)
    for _ in range(M):
        u = u - nu * (u - np.roll(u, 1))   # np.roll(u, 1)[j] = u[j-1]
    return x, u0, u, M


def blowup(N, nu, cap=CAP):
    _, u = initial(N)
    for n in range(cap + 1):
        if np.max(np.abs(u)) > THR:
            return n, u
        u = u - nu * (u - np.roll(u, 1))
    return None, u


# ---------------- answer-key helpers (not part of the package) ----------------
def binomial_exact(N, nu, M):
    """Upwind = convolution with Binomial(M, nu): u_M[j] = sum_k C(M,k) nu^k (1-nu)^(M-k) u0[j-k]."""
    _, u0 = initial(N)
    out = np.zeros(N)
    for k in range(M + 1):
        lw = (math.lgamma(M + 1) - math.lgamma(k + 1) - math.lgamma(M - k + 1)
              + k * math.log(nu) + (M - k) * math.log1p(-nu))
        if lw > -700:
            out += math.exp(lw) * np.roll(u0, k)
    return out


def lax_wendroff(N, nu):
    _, u0 = initial(N)
    u = u0.copy()
    for _ in range(round(N / nu)):
        up, um = np.roll(u, -1), np.roll(u, 1)
        u = u - 0.5 * nu * (up - um) + 0.5 * nu * nu * (up - 2 * u + um)
    return u0, u


def main():
    t0 = time.time()
    rows, peaks, maxdiff = [], {}, {}
    for nu in NUS:
        for N in NS:
            x, u0, u, M = one_revolution(N, nu)
            peaks[(N, nu)] = float(u.max())
            maxdiff[(N, nu)] = float(np.max(np.abs(u - u0)))
            for j in range(N):
                rows.append((N, nu, j, x[j], u0[j], u[j]))
    with open(OUT / "data.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["N", "nu", "j", "x", "u0", "u_after_one_revolution"])
        for N, nu, j, xx, a, b in rows:
            wr.writerow([N, f"{nu:g}", j, f"{xx:.10g}", f"{a:.10e}", f"{b:.10e}"])

    print("== peak after one revolution (max_j u_j) ==")
    for nu in NUS:
        print(f"nu={nu:<4g}: " + ", ".join(f"N={N}: {peaks[(N, nu)]:.6f}" for N in NS)
              + "   steps M = " + ", ".join(str(round(N / nu)) for N in NS))
    print("nu=1 max|u_M - u0|: " + ", ".join(f"N={N}: {maxdiff[(N, 1.0)]:.2e}" for N in NS))
    kbig = {}
    for N in NS[1:]:          # the README lists N = 128, 256, 512
        k, u = blowup(N, NU_BIG)
        alt = float(np.mean(np.sign(u) != np.sign(np.roll(u, 1))))
        kbig[N] = k
        print(f"nu={NU_BIG} N={N}: K = {k} (first step with max|u| > 10); fraction of sign changes between "
              f"neighbours at K: {alt:.2f}")

    print("\n== answer key (only what the user established in the log) ==")
    print("per step: u_new[j] = (1 - nu) u[j] + nu u[j-1]: a copy that stays (weight 1 - nu) plus a copy shifted")
    print("  one cell (weight nu). After M = N/nu steps the shift weights are Binomial(M, nu): mean N cells = one")
    print("  revolution, variance M nu (1-nu) = N (1-nu) cells^2 = (1-nu) h in x^2. Gaussian: sigma^2 -> sigma0^2 +")
    print("  (1-nu) h, so peak ~ sigma0 / sqrt(sigma0^2 + (1-nu) h): smaller nu -> more steps -> more spreading;")
    print("  nu = 1 -> pure shift.")
    for nu in NUS[1:]:
        print(f"nu={nu}: formula peaks " + ", ".join(
            f"N={N}: {SIG / math.sqrt(SIG ** 2 + (1 - nu) / N):.6f}" for N in NS))
    for nu in (0.8, 0.5, 0.1):
        _, u0, u, M = one_revolution(128, nu)
        print(f"binomial check N=128 nu={nu}: max|run - binomial convolution| = "
              f"{np.max(np.abs(u - binomial_exact(128, nu, M))):.1e}")
    _, _, u, M = one_revolution(1024, 0.5)
    print(f"PREDICTION TARGET nu=0.5 N=1024: M={M}, peak = {u.max():.6f} "
          f"(formula {SIG / math.sqrt(SIG ** 2 + 0.5 / 1024):.6f})")
    print("nu > 1: an alternating +a, -a pattern is multiplied by 1 - 2nu per step (-1.1 at nu = 1.05), so its")
    print("  amplitude grows by |1 - 2nu| > 1 per step.")
    u0, ul = lax_wendroff(128, 0.5)
    print(f"goal 3, N=128 nu=0.5: upwind peak error {1 - peaks[(128, 0.5)]:.4f}; Lax-Wendroff peak {ul.max():.6f} "
          f"(error {1 - ul.max():.4f}, about {(1 - peaks[(128, 0.5)]) / (1 - ul.max()):.1f}x smaller)")

    if "noplot" not in sys.argv[1:]:
        plot(rows, peaks)
    print(f"done in {time.time() - t0:.0f}s")


# ---------------- plot (reference palette: blue ordinal ramp, muted gray for the initial pulse) ----------------
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
RAMP = {0.8: "#86b6ef", 0.5: "#3987e5", 0.2: "#1c5cab", 0.1: "#0d366b"}   # blue steps 250/400/550/700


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


def plot(rows, peaks):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.family"] = "DejaVu Sans"
    fig = plt.figure(figsize=(12.5, 5.6), dpi=150, facecolor=SURFACE)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.35, 1.0], left=0.07, right=0.95, top=0.78, bottom=0.16, wspace=0.22)

    ax = fig.add_subplot(gs[0])
    style(ax)
    pts = [(xx, a) for N, nu, j, xx, a, b in rows if N == PLOT_N and nu == 1.0]
    ax.plot([p[0] for p in pts], [p[1] for p in pts], color=MUTED, linewidth=1.6,
            label="initial pulse  (ν = 1 after one revolution: same to 1e-20)")
    for nu, col in RAMP.items():
        pts = [(xx, b) for N, nn, j, xx, a, b in rows if N == PLOT_N and nn == nu]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=col, linewidth=1.6,
                solid_joinstyle="round", solid_capstyle="round", label=f"ν = {nu:g}")
    ax.set_xlim(0.2, 0.8)
    ax.set_ylim(0, 1.08)
    ax.set_xlabel("x", fontsize=9.5, color=INK2)
    ax.set_ylabel("u", fontsize=9.5, color=INK2)
    ax.set_title(f"N = {PLOT_N}: the pulse after one revolution (t = 1)", fontsize=10.5, color=INK, loc="left", pad=8)
    ax.legend(loc="upper left", frameon=False, fontsize=8.5, labelcolor=INK2)

    ax2 = fig.add_subplot(gs[1])
    style(ax2)
    ax2.plot(NS, [peaks[(N, 1.0)] for N in NS], color=MUTED, linewidth=1.6, marker="o", markersize=5,
             label="ν = 1")
    for nu, col in RAMP.items():
        ys = [peaks[(N, nu)] for N in NS]
        ax2.plot(NS, ys, color=col, linewidth=1.6, marker="o", markersize=5, label=f"ν = {nu:g}")
        dy = {0.2: 5, 0.1: -6}.get(nu, 0)
        ax2.annotate(f"ν = {nu:g}", (NS[-1], ys[-1]), xytext=(7, dy), textcoords="offset points",
                     fontsize=8.5, color=INK2, ha="left", va="center")
    ax2.annotate("ν = 1", (NS[-1], 1.0), xytext=(7, 0), textcoords="offset points", fontsize=8.5, color=INK2,
                 ha="left", va="center")
    ax2.set_xscale("log", base=2)
    ax2.set_xticks(NS)
    ax2.set_xticklabels([str(N) for N in NS])
    ax2.minorticks_off()
    ax2.set_xlim(52, 700)
    ax2.set_ylim(0.3, 1.05)
    ax2.set_xlabel("N (cells around the ring)", fontsize=9.5, color=INK2)
    ax2.set_ylabel("peak after one revolution", fontsize=9.5, color=INK2)
    ax2.set_title("Peak height after one revolution", fontsize=10.5, color=INK, loc="left", pad=8)

    fig.text(0.07, 0.945, "First-order upwind advection: a pulse carried once around a ring",
             fontsize=12.5, color=INK, va="bottom")
    fig.text(0.07, 0.915, "u_t + u_x = 0 on a periodic ring of length 1; u0 = exp(−(x − 0.5)² / (2·0.05²)); "
             "each step u ← u − ν (u − u[j−1]), ν = Δt/h; N/ν steps = one revolution; FP64.",
             fontsize=9, color=INK2, va="bottom")
    fig.text(0.07, 0.888, "The exact solution after one revolution is the initial pulse.",
             fontsize=9, color=INK2, va="bottom")
    fig.text(0.07, 0.03, "Left: N = 128, x from 0.2 to 0.8 (the pulse is ~0 elsewhere). Right: N on a log scale; "
             "all values in the README table and data.csv.", fontsize=8.5, color=MUTED, va="bottom")
    fig.savefig(OUT / "phenomenon.png", facecolor=SURFACE)
    plt.close(fig)


def plot_only():
    rows, peaks = [], {}
    with open(OUT / "data.csv", encoding="utf-8") as fh:
        for rec in csv.DictReader(fh):
            row = (int(rec["N"]), float(rec["nu"]), int(rec["j"]), float(rec["x"]), float(rec["u0"]),
                   float(rec["u_after_one_revolution"]))
            rows.append(row)
    for N in NS:
        for nu in NUS:
            peaks[(N, nu)] = max(r[5] for r in rows if r[0] == N and r[1] == nu)
    plot(rows, peaks)


if __name__ == "__main__":
    if "plot" in sys.argv[1:]:
        plot_only()
    else:
        main()
