"""Generate the phenomenon package for puzzle 08 (02's projection on a staggered grid:
phi at cell centres, u on vertical faces, v on horizontal faces; two ways of writing Jacobi).

Archived 2026-12-02 when the user closed the exercise (goal 1, the first and third
questions of goal 2 and most of the second done; one point of the second question and
the optional goal 3 are kept open in the log). This is the script that produced
../data.csv and ../phenomenon.png on 2026-11-19 (Windows 11, Python 3.13.12, NumPy 2.4.6,
matplotlib 3.10.8), written by Claude in the coordinator session. Outputs go to
./output/, so a rerun does not overwrite the puzzle files and can be compared with them.

Removed from this copy: the coordinator's other answer-key checks, including everything
that touches the points still open in the log. The answer-key part keeps only what the
user has already established. Data generation and the plot are unchanged.

Run from this folder:  python gen_and_plot.py          (data + checks + plot, about 3 minutes)
                       python gen_and_plot.py plot     (redraw from output/data.csv)
answer_key.txt is the stdout of a rerun of this copy on 2026-12-02.
indep_check.py re-implements the setting from the README text alone (no import of this
script) and prints variant B's stop counts and variant A's stalled residuals.
"""
import csv
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"
OUT.mkdir(exist_ok=True)

PI = np.pi
NS = [16, 32, 64, 128]
TOL = 1e-8
CAP = 200_000
PLOT_N = 32
DATA_02 = Path(r"D:\Dev\repos\poisson-to-ns\02-projection\data.csv")


# ---------------- the puzzle run ----------------
def u_star(N):
    """02's u* sampled at the face midpoints; normal components on the walls set to 0."""
    h = 1.0 / N
    xf = np.arange(N + 1) * h
    xc = (np.arange(N) + 0.5) * h
    Xu, Yu = np.meshgrid(xf, xc, indexing="ij")          # u: shape (N+1, N), at (i h, (j+1/2) h)
    Xv, Yv = np.meshgrid(xc, xf, indexing="ij")          # v: shape (N, N+1), at ((i+1/2) h, j h)
    u = 2 * PI * np.sin(2 * PI * Xu) * np.cos(2 * PI * Yu) - PI * np.sin(PI * Xu) * np.cos(PI * Yu)
    v = -2 * PI * np.cos(2 * PI * Xv) * np.sin(2 * PI * Yv) - PI * np.cos(PI * Xv) * np.sin(PI * Yv)
    u[0, :] = 0.0
    u[-1, :] = 0.0
    v[:, 0] = 0.0
    v[:, -1] = 0.0
    return h, u, v


def divergence(u, v, h):
    return (u[1:, :] - u[:-1, :]) / h + (v[:, 1:] - v[:, :-1]) / h


def gradient(phi, h):
    N = phi.shape[0]
    gx = np.zeros((N + 1, N))
    gy = np.zeros((N, N + 1))
    gx[1:-1, :] = (phi[1:, :] - phi[:-1, :]) / h
    gy[:, 1:-1] = (phi[:, 1:] - phi[:, :-1]) / h
    return gx, gy


def neighbour_sum_and_count(phi):
    S = np.zeros_like(phi)
    S[1:, :] += phi[:-1, :]
    S[:-1, :] += phi[1:, :]
    S[:, 1:] += phi[:, :-1]
    S[:, :-1] += phi[:, 1:]
    cnt = np.full_like(phi, 4.0)
    cnt[0, :] -= 1
    cnt[-1, :] -= 1
    cnt[:, 0] -= 1
    cnt[:, -1] -= 1
    return S, cnt


def laplacian(phi, h):
    S, cnt = neighbour_sum_and_count(phi)
    return (S - cnt * phi) / (h * h)


def record(k):
    return k <= 1000 or k % 100 == 0


def jacobi(N, variant, omega=1.0, cap=CAP, keep=True):
    h, us, vs = u_star(N)
    f = divergence(us, vs, h)
    phi = np.zeros((N, N))
    rows = []
    for k in range(cap + 1):
        r = f - laplacian(phi, h)
        gx, gy = gradient(phi, h)
        d = divergence(us - gx, vs - gy, h)
        rm, dm = float(np.max(np.abs(r))), float(np.max(np.abs(d)))
        stop = rm < TOL
        if keep and (record(k) or stop or k == cap):
            rows.append((variant, N, k, rm, dm))
        if stop:
            return k, rm, dm, rows, phi
        if k == cap:
            break
        if variant == "A":                       # divide by the number of neighbours
            S, cnt = neighbour_sum_and_count(phi)
            new = (S - h * h * f) / cnt
        else:                                    # mirrored ghost cells, divide by 4
            P = np.pad(phi, 1, mode="edge")
            S = P[:-2, 1:-1] + P[2:, 1:-1] + P[1:-1, :-2] + P[1:-1, 2:]
            new = (S - h * h * f) / 4.0
        phi = (1 - omega) * phi + omega * new
    return None, rm, dm, rows, phi


# ---------------- answer-key helpers ----------------
def plain_cg(N, tol=TOL, cap=10_000):
    h, us, vs = u_star(N)
    b = -divergence(us, vs, h)
    A = lambda p: -laplacian(p, h)
    x = np.zeros((N, N))
    r = b.copy()
    p = r.copy()
    rr = float(np.sum(r * r))
    for k in range(cap + 1):
        if np.max(np.abs(r)) < tol:
            gx, gy = gradient(x, h)
            return k, float(np.max(np.abs(divergence(us - gx, vs - gy, h))))
        q = A(p)
        a = rr / float(np.sum(p * q))
        x += a * p
        r -= a * q
        rn = float(np.sum(r * r))
        p = r + (rn / rr) * p
        rr = rn
    return None, None


def main():
    t0 = time.time()
    rows_all, res = [], {}
    for variant in ("A", "B"):
        for N in NS:
            K, rm, dm, rows, _ = jacobi(N, variant)
            rows_all.extend(rows)
            res[(variant, N)] = (K, rm, dm)
            gap = max(abs(r[3] - r[4]) for r in rows)
            print(f"variant {variant} N={N}: K={K} last max|r|={rm:.4e} max|div|={dm:.4e} "
                  f"max over recorded k of |max|r| - max|div|| = {gap:.1e} ({time.time() - t0:.0f}s)", flush=True)
    with open(OUT / "data.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["variant", "N", "k", "max_abs_residual", "max_abs_div"])
        for v, N, k, rm, dm in rows_all:
            wr.writerow([v, N, k, f"{rm:.10e}", f"{dm:.10e}"])

    print("\n== answer key (only what the user established in the log) ==")
    print("Q1: on the staggered grid, the divergence of the face gradient is the cell-centred 5-point Laplacian")
    print("  cell by cell, walls included (D_h G_h = L_h), so div u_k = div u* - L_h phi_k = r_k at every sweep.")
    print("  On 02's node grid the two central differences reach i-2, i, i+2 instead of i-1, i, i+1.")
    for N in NS:
        h, us, vs = u_star(N)
        print(f"  N={N}: plain sum of div u* times h^2 = {np.sum(divergence(us, vs, h)) * h * h:.1e}")
    print("Q2 (the parts in the log): next to one wall, B's new value = 3/4 of A's new value + 1/4 of the old")
    print("  value. Under A a checkerboard error is multiplied by -1 every sweep (all real neighbours have the")
    print("  opposite sign). Under B the mode cos(pi x) cos(pi y) is multiplied by cos(pi h) at every cell, walls")
    print("  included, as on 02's node grid with reflect, so the stop counts are close to 02's.")
    print("Q3: L_h is symmetric in the plain inner product, no weights needed; the right-hand side is a single")
    print("  eigenmode, so plain CG stops after 1 step:")
    for N in NS:
        K, dm = plain_cg(N)
        print(f"  N={N}: plain CG K={K}, max|div| = {dm:.2e}")

    if "noplot" not in sys.argv[1:]:
        plot(rows_all)
    print(f"done in {time.time() - t0:.0f}s")


# ---------------- plot ----------------
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
COL = {"A": "#2a78d6", "B": "#eb6834"}


def style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
        ax.spines[s].set_linewidth(0.8)
    ax.tick_params(colors=MUTED, labelcolor=INK2, labelsize=9, width=0.8, which="both")


def draw_layout(ax):
    n = 3
    ax.set_facecolor(SURFACE)
    ax.set_aspect("equal")
    ax.axis("off")
    for k in range(n + 1):
        lw = 2.2 if k == 0 else 0.9
        ax.plot([k, k], [0, n], color=INK if k == 0 else AXIS, linewidth=lw)
        ax.plot([0, n], [k, k], color=INK if k == 0 else AXIS, linewidth=lw)
    for i in range(n):
        for j in range(n):
            ax.plot(i + 0.5, j + 0.5, "o", color=INK, markersize=6)
    for i in range(n + 1):
        for j in range(n):
            col = MUTED if i == 0 else COL["A"]
            ax.annotate("", xy=(i + 0.17, j + 0.5), xytext=(i - 0.17, j + 0.5),
                        arrowprops=dict(arrowstyle="-|>", color=col, lw=1.4))
    for i in range(n):
        for j in range(n + 1):
            col = MUTED if j == 0 else COL["B"]
            ax.annotate("", xy=(i + 0.5, j + 0.17), xytext=(i + 0.5, j - 0.17),
                        arrowprops=dict(arrowstyle="-|>", color=col, lw=1.4))
    ax.text(0.62, 0.62, "φ, div", fontsize=8.5, color=INK2)
    ax.text(1.05, 1.62, "u", fontsize=9, color=COL["A"])
    ax.text(1.62, 1.05, "v", fontsize=9, color=COL["B"])
    ax.text(-0.1, -0.42, "walls (thick): u = 0 on vertical walls, v = 0 on horizontal walls", fontsize=8,
            color=MUTED)
    ax.set_xlim(-0.35, n + 0.25)
    ax.set_ylim(-0.6, n + 0.25)
    ax.set_title("Staggered layout (corner of the box)", fontsize=10.5, color=INK, loc="left", pad=8)


def plot(rows):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.family"] = "DejaVu Sans"
    fig = plt.figure(figsize=(12.5, 5.6), dpi=150, facecolor=SURFACE)
    gs = fig.add_gridspec(1, 2, width_ratios=[0.8, 1.35], left=0.04, right=0.95, top=0.78, bottom=0.15, wspace=0.12)
    draw_layout(fig.add_subplot(gs[0]))

    ax = fig.add_subplot(gs[1])
    style(ax)
    ax.grid(True, which="major", axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    pts02 = []
    with open(DATA_02, encoding="utf-8") as fh:
        for rec in csv.DictReader(fh):
            if int(rec["N"]) == PLOT_N and int(rec["k"]) >= 1:
                pts02.append((int(rec["k"]), float(rec["max_abs_div"])))
    ax.plot([p[0] for p in pts02], [p[1] for p in pts02], color=MUTED, linewidth=1.5,
            label="02 (node grid, same u*)")
    names = {"A": "staggered, Jacobi A (÷ neighbour count)", "B": "staggered, Jacobi B (mirror ghost, ÷ 4)"}
    for v in ("A", "B"):
        pts = [(k, dm) for vv, N, k, rm, dm in rows if vv == v and N == PLOT_N and k >= 1]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=COL[v], linewidth=1.5, label=names[v])
    ax.axhline(TOL, color=MUTED, linewidth=0.8)
    ax.text(1.3, TOL * 1.6, "1e-8", fontsize=8, color=MUTED, va="bottom")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1, 3e5)
    ax.set_ylim(3e-9, 50)
    ax.set_xlabel("Jacobi sweep k", fontsize=9.5, color=INK2)
    ax.set_ylabel("max |div u_k| over all cells", fontsize=9.5, color=INK2)
    ax.set_title(f"N = {PLOT_N}: divergence after the correction", fontsize=10.5, color=INK, loc="left", pad=8)
    ax.legend(loc="upper right", frameon=False, fontsize=8.5, labelcolor=INK2)

    fig.text(0.04, 0.945, "02's projection on a staggered grid", fontsize=12.5, color=INK, va="bottom")
    fig.text(0.04, 0.915, "Same u* as 02, sampled at face midpoints; div at cell centres; correction u = u* − grad_h φ "
             "on interior faces; L_h φ = div u* solved by Jacobi from φ = 0, FP64, stop at max|r| < 1e-8, cap 200,000.",
             fontsize=8.6, color=INK2, va="bottom")
    fig.text(0.04, 0.888, "On the staggered grid, max|div u_k| and the Poisson residual max|r_k| agree at every sweep "
             "(differences at rounding level, below 1e-11).", fontsize=8.6, color=INK2, va="bottom")
    fig.text(0.04, 0.03, "Right: both axes logarithmic; Jacobi B stops at k = 4,434 (02 also took 4,434 sweeps); "
             "Jacobi A does not stop by 200,000. Other N: README table and data.csv.", fontsize=8.5, color=MUTED,
             va="bottom")
    fig.savefig(OUT / "phenomenon.png", facecolor=SURFACE)
    plt.close(fig)


def plot_only():
    rows = []
    with open(OUT / "data.csv", encoding="utf-8") as fh:
        for rec in csv.DictReader(fh):
            rows.append((rec["variant"], int(rec["N"]), int(rec["k"]), float(rec["max_abs_residual"]),
                         float(rec["max_abs_div"])))
    plot(rows)


if __name__ == "__main__":
    if "plot" in sys.argv[1:]:
        plot_only()
    else:
        main()
