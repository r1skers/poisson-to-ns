"""Generate the phenomenon package for puzzle 07 (inviscid Burgers, a moving shock, two
upwind discretisations of the same equation).

Archived 2026-12-02 when the user closed the exercise (goal 1, the second and third
questions of goal 2 and part of the optional goal 3 done; the first question of goal 2
and the rest of goal 3 are kept open in the log). This is the script that produced
../data.csv, ../shock_history.csv and ../phenomenon.png on 2026-11-15 (Windows 11,
Python 3.13.12, NumPy 2.4.6, matplotlib 3.10.8), written by Claude in the coordinator
session. Outputs go to ./output/, so a rerun does not overwrite the puzzle files and can
be compared with them.

Removed from this copy: the coordinator's other answer-key checks, including everything
that touches the questions still open in the log. The answer-key part keeps only what
the user has already established. Data generation and the plot are unchanged.

Run from this folder:  python gen_and_plot.py          (data + checks + plot, about a minute)
                       python gen_and_plot.py plot     (redraw from output/*.csv)
answer_key.txt is the stdout of a rerun of this copy on 2026-12-02.
indep_check.py re-implements the setting from the README text alone (no import of this
script) and prints the shock positions of both forms for the six N.
"""
import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"
OUT.mkdir(exist_ok=True)

NS = [50, 100, 200, 400, 800, 1600]
FORMS = ["A", "B"]
X0, T_END = 0.25, 0.4
HIST_N = 400
PLOT_N = 200


# ---------------- the puzzle run ----------------
def run(N, form, uL=2.0, uR=1.0, t_end=T_END, history=False):
    h = 1.0 / N
    x = np.arange(N + 1) * h
    u = np.where(x < X0, uL, uR)
    dt = 0.5 * h / uL
    lam = dt / h
    M = round(t_end / dt)
    hist = [(0, 0.0, shock_position(x, u, uL, uR))] if history else []
    for n in range(M):
        um, uj = u[:-1], u[1:]                       # u_{j-1}, u_j for j = 1..N
        if form == "A":
            new = uj - lam * (uj * uj - um * um) / 2   # difference of u^2/2
        else:
            new = uj - lam * uj * (uj - um)            # u times the difference of u
        u = np.concatenate([[uL], new])              # inflow: u_0 stays uL
        if history:
            hist.append((n + 1, (n + 1) * dt, shock_position(x, u, uL, uR)))
    return x, u, M, hist


def shock_position(x, u, uL, uR):
    """x where u crosses (uL + uR)/2 going down, linear interpolation between the two nodes."""
    mid = 0.5 * (uL + uR)
    idx = np.where((u[:-1] >= mid) & (u[1:] < mid))[0]
    if len(idx) == 0:
        return float("nan")
    j = idx[-1]
    return float(x[j] + (u[j] - mid) / (u[j] - u[j + 1]) * (x[j + 1] - x[j]))


def main():
    rows, xs, hist_rows, hists = [], {}, [], {}
    for form in FORMS:
        for N in NS:
            x, u, M, hist = run(N, form, history=(N == HIST_N))
            xs[(form, N)] = shock_position(x, u, 2.0, 1.0)
            for j in range(N + 1):
                rows.append((form, N, j, x[j], u[j]))
            if hist:
                hists[form] = hist
                for n, t, p in hist:
                    hist_rows.append((form, N, n, t, p))
    with open(OUT / "data.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["form", "N", "j", "x", "u_at_t_0.4"])
        for f, N, j, xx, uu in rows:
            wr.writerow([f, N, j, f"{xx:.10g}", f"{uu:.10e}"])
    with open(OUT / "shock_history.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["form", "N", "n", "t", "x_shock"])
        for f, N, n, t, p in hist_rows:
            wr.writerow([f, N, n, f"{t:.10g}", f"{p:.10e}"])

    print("== shock position at t = 0.4 (exact 0.85) ==")
    for N in NS:
        print(f"N={N:<5} steps={round(T_END / (0.5 / N / 2.0)):<5} A: {xs[('A', N)]:.4f}   B: {xs[('B', N)]:.4f}")
    for form in FORMS:
        t = np.array([h[1] for h in hists[form]])
        p = np.array([h[2] for h in hists[form]])
        sel = t >= 0.1
        print(f"N={HIST_N} form {form}: fitted speed over 0.1 <= t <= 0.4: {np.polyfit(t[sel], p[sel], 1)[0]:.4f}")
    x, uA, _, _ = run(PLOT_N, "A")
    _, uB, _, _ = run(PLOT_N, "B")
    print(f"N={PLOT_N}: A min/max {uA.min():.6f}/{uA.max():.6f}, B min/max {uB.min():.6f}/{uB.max():.6f}")

    print("\n== answer key (only what the user established in the log) ==")
    print("flux balance: on a fixed interval around the shock the area under u grows at F(uL) - F(uR), with")
    print("  F = u^2/2; a step that moves by dx_s adds (uL - uR) dx_s, so s = (F(uL) - F(uR)) / (uL - uR) = 1.5.")
    print("  With viscosity, a shape-keeping wave U(x - s t) joining the same flat states has the same s = 1.5.")
    print("prediction, uL=1.2, uR=0.4 (dt = 0.5 h / uL): shock at t = 0.4 at 0.25 + 0.8*0.4 = 0.57; form A:")
    for N in (200, 800, 1600):
        xa, ua, _, _ = run(N, "A", 1.2, 0.4)
        print(f"  N={N}: A {shock_position(xa, ua, 1.2, 0.4):.4f}")

    if "noplot" not in sys.argv[1:]:
        plot(rows, hist_rows)


# ---------------- plot (reference palette: categorical slots 1-2, muted gray for the exact solution) ----------------
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
COL = {"A": "#2a78d6", "B": "#eb6834"}
LABEL = {"A": "form A: difference of u²/2", "B": "form B: u × difference of u"}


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


def plot(rows, hist_rows):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.family"] = "DejaVu Sans"
    fig = plt.figure(figsize=(12.5, 5.6), dpi=150, facecolor=SURFACE)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.2, 1.0], left=0.07, right=0.95, top=0.78, bottom=0.16, wspace=0.22)

    ax = fig.add_subplot(gs[0])
    style(ax)
    xe = np.array([0.6, 0.85, 0.85, 1.0])
    ax.plot(xe, [2, 2, 1, 1], color=MUTED, linewidth=1.6, label="exact: shock at 0.25 + 1.5 t")
    for f in FORMS:
        pts = [(xx, uu) for ff, N, j, xx, uu in rows if ff == f and N == PLOT_N and xx >= 0.6 - 1e-12]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=COL[f], linewidth=1.5, marker="o", markersize=3.5,
                label=LABEL[f])
    ax.set_xlim(0.6, 1.0)
    ax.set_ylim(0.9, 2.1)
    ax.set_xlabel("x", fontsize=9.5, color=INK2)
    ax.set_ylabel("u", fontsize=9.5, color=INK2)
    ax.set_title(f"N = {PLOT_N}: u at t = 0.4", fontsize=10.5, color=INK, loc="left", pad=8)
    ax.legend(loc="upper right", frameon=False, fontsize=8.5, labelcolor=INK2)

    ax2 = fig.add_subplot(gs[1])
    style(ax2)
    t = np.linspace(0, T_END, 2)
    ax2.plot(t, X0 + 1.5 * t, color=MUTED, linewidth=1.6, label="exact")
    for f in FORMS:
        pts = [(tt, p) for ff, N, n, tt, p in hist_rows if ff == f]
        ax2.plot([p[0] for p in pts], [p[1] for p in pts], color=COL[f], linewidth=1.5, label=f"form {f}")
        ax2.annotate(f"form {f}", (pts[-1][0], pts[-1][1]), xytext=(6, -3),
                     textcoords="offset points", fontsize=8.5, color=INK2, ha="left", va="center")
    ax2.annotate("exact", (T_END, X0 + 1.5 * T_END), xytext=(6, 11), textcoords="offset points", fontsize=8.5,
                 color=INK2, ha="left", va="center")
    ax2.set_xlim(0, 0.46)
    ax2.set_ylim(0.2, 0.9)
    ax2.set_xlabel("t", fontsize=9.5, color=INK2)
    ax2.set_ylabel("shock position (where u = 1.5)", fontsize=9.5, color=INK2)
    ax2.set_title(f"N = {HIST_N}: shock position vs time", fontsize=10.5, color=INK, loc="left", pad=8)

    fig.text(0.07, 0.945, "Inviscid Burgers: one shock, two upwind discretisations", fontsize=12.5, color=INK,
             va="bottom")
    fig.text(0.07, 0.915, "u_t + u u_x = 0 on [0, 1]; u = 2 left of x = 0.25, 1 right of it; inflow u(0) = 2; "
             "Δt = h/4 (0.5 h / max u); both forms use u_j and u_(j−1); FP64.", fontsize=9, color=INK2,
             va="bottom")
    fig.text(0.07, 0.888, "For smooth u the two forms are the same equation: u u_x = (u²/2)_x.",
             fontsize=9, color=INK2, va="bottom")
    fig.text(0.07, 0.03, "Left: x from 0.6 to 1 (u = 2 further left). Right: the exact line and form A overlap. "
             "Shock positions for N = 50 to 1600 in the README table.", fontsize=8.5, color=MUTED, va="bottom")
    fig.savefig(OUT / "phenomenon.png", facecolor=SURFACE)
    plt.close(fig)


def plot_only():
    rows, hist_rows = [], []
    with open(OUT / "data.csv", encoding="utf-8") as fh:
        for rec in csv.DictReader(fh):
            rows.append((rec["form"], int(rec["N"]), int(rec["j"]), float(rec["x"]), float(rec["u_at_t_0.4"])))
    with open(OUT / "shock_history.csv", encoding="utf-8") as fh:
        for rec in csv.DictReader(fh):
            hist_rows.append((rec["form"], int(rec["N"]), int(rec["n"]), float(rec["t"]), float(rec["x_shock"])))
    plot(rows, hist_rows)


if __name__ == "__main__":
    if "plot" in sys.argv[1:]:
        plot_only()
    else:
        main()
