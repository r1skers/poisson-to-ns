"""Generate the phenomenon package for puzzle 02 (projection step on the 01 node grid).

Archived 2026-10-31 after the exercise (goals 1-2 done, optional goal 3 skipped by
the user). This is the script that produced ../data.csv and ../phenomenon.png on
2026-10-28 (Windows 11, Python 3.13.12, NumPy 2.4.6, matplotlib 3.10.8), written
by Claude in the coordinator session. Outputs go to ./output/, so a rerun does
not overwrite the puzzle files and can be compared with them.

Removed from this copy: the answer-key checks for the optional goal 3 (ways to
make the corrected divergence follow the Poisson residual). The coordinator keeps
them for a possible later puzzle. Data generation and the plateau checks are
unchanged.

Run from this folder:  python gen_and_plot.py          (data + checks + plot, ~10 s)
                       python gen_and_plot.py plot     (redraw from output/data.csv)
answer_key.txt is the stdout of the original run, with the goal-3 lines removed.
indep_check.py re-implements the setting from the README text alone (no import
of this script) and prints K, max|r|, max|div u_K| for N = 16..128.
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

TOL = 1e-8          # same stopping rule as 01
CAP = 200_000
NS = [16, 32, 64, 128]
EVERY = {16: 5, 32: 20, 64: 80, 128: 320}   # about N^2/50 sweeps between records
PI = math.pi


# ---------------- field ----------------
def nodes(N):
    x = np.linspace(0.0, 1.0, N + 1)
    return np.meshgrid(x, x, indexing="ij")


def solenoidal(X, Y):
    """u_s = (d chi/dy, -d chi/dx), chi = sin(2 pi x) sin(2 pi y)."""
    return (2 * PI * np.sin(2 * PI * X) * np.cos(2 * PI * Y),
            -2 * PI * np.cos(2 * PI * X) * np.sin(2 * PI * Y))


def gradient_part(X, Y):
    """grad psi, psi = cos(pi x) cos(pi y)."""
    return (-PI * np.sin(PI * X) * np.cos(PI * Y),
            -PI * np.cos(PI * X) * np.sin(PI * Y))


def zero_normal(u, v):
    u[0, :] = 0.0
    u[-1, :] = 0.0
    v[:, 0] = 0.0
    v[:, -1] = 0.0
    return u, v


def u_star(N):
    X, Y = nodes(N)
    us, vs = solenoidal(X, Y)
    ug, vg = gradient_part(X, Y)
    return zero_normal(us + ug, vs + vg)


def u_sol(N):
    X, Y = nodes(N)
    us, vs = solenoidal(X, Y)
    return zero_normal(us, vs)


# ---------------- operators on the node grid ----------------
def div_h(u, v, h):
    """Central differences at every node; normal velocity odd-mirrored outside the walls."""
    d = np.empty_like(u)
    d[1:-1, :] = (u[2:, :] - u[:-2, :]) / (2 * h)
    d[0, :] = (u[1, :] - (-u[1, :])) / (2 * h)       # u[-1, j]  = -u[1, j]
    d[-1, :] = ((-u[-2, :]) - u[-2, :]) / (2 * h)    # u[N+1, j] = -u[N-1, j]
    e = np.empty_like(v)
    e[:, 1:-1] = (v[:, 2:] - v[:, :-2]) / (2 * h)
    e[:, 0] = (v[:, 1] - (-v[:, 1])) / (2 * h)
    e[:, -1] = ((-v[:, -2]) - v[:, -2]) / (2 * h)
    return d + e


def grad_h(phi, h):
    """Central differences at every node; phi even-mirrored outside the walls (as in 01)."""
    gx = np.zeros_like(phi)
    gy = np.zeros_like(phi)
    gx[1:-1, :] = (phi[2:, :] - phi[:-2, :]) / (2 * h)   # wall rows: (phi[1] - phi[1]) / 2h = 0
    gy[:, 1:-1] = (phi[:, 2:] - phi[:, :-2]) / (2 * h)
    return gx, gy


def A5(phi, h):
    """01's operator: (4 phi - four neighbours) / h^2 with mirrored ghosts."""
    P = np.pad(phi, 1, mode="reflect")
    nb = P[2:, 1:-1] + P[:-2, 1:-1] + P[1:-1, 2:] + P[1:-1, :-2]
    return (4.0 * phi - nb) / (h * h)


def DG(phi, h):
    return div_h(*grad_h(phi, h), h)


# ---------------- the puzzle run: 01's Jacobi, then correct ----------------
def project(N, u, v, every=None, tol=TOL, cap=CAP):
    """Solve A_h phi = f, f = -div_h u*, by 01's Jacobi (residual checked before each update)."""
    h = 1.0 / N
    h2 = h * h
    f = -div_h(u, v, h)
    P = np.zeros((N + 3, N + 3))
    rows = []
    k = 0
    while True:
        P[0, 1:-1] = P[2, 1:-1]
        P[-1, 1:-1] = P[-3, 1:-1]
        P[1:-1, 0] = P[1:-1, 2]
        P[1:-1, -1] = P[1:-1, -3]
        p = P[1:-1, 1:-1]
        nb = P[2:, 1:-1] + P[:-2, 1:-1] + P[1:-1, 2:] + P[1:-1, :-2]
        r = f - (4.0 * p - nb) / h2
        rmax = float(np.max(np.abs(r)))
        stop = rmax < tol
        if every and (k % every == 0 or stop or k == cap):
            gx, gy = grad_h(p, h)
            dmax = float(np.max(np.abs(div_h(u - gx, v - gy, h))))
            rows.append((N, k, rmax, dmax))
        if stop or k == cap:
            break
        P[1:-1, 1:-1] = (nb + h2 * f) / 4.0
        k += 1
    return P[1:-1, 1:-1].copy(), (k if stop else None), rmax, rows


def main():
    t0 = time.time()
    rows_all = []
    res = {}
    for N in NS:
        u, v = u_star(N)
        phi, K, rlast, rows = project(N, u, v, every=EVERY[N])
        rows_all.extend(rows)
        h = 1.0 / N
        gx, gy = grad_h(phi, h)
        uK, vK = u - gx, v - gy
        dK = div_h(uK, vK, h)
        res[N] = dict(K=K, r=rlast, d=float(np.max(np.abs(dK))), phi=phi, rows=rows,
                      uK=uK, vK=vK, dK=dK, u=u, v=v)
        print(f"ran N={N}: K={K} max|r|={rlast:.6e} max|div u_K|={res[N]['d']:.7e} "
              f"({time.time() - t0:.1f}s)", flush=True)

    with open(OUT / "data.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["N", "k", "max_abs_residual", "max_abs_div"])
        for N, k, rmax, dmax in rows_all:
            wr.writerow([N, k, f"{rmax:.10e}", f"{dmax:.10e}"])

    print("\n== answer key ==")
    print("cause: L (compact 5-point) != div_h grad_h (wide 2h stencil) on the collocated grid;")
    print("       div_h u_k = -r_k + (L - D G) phi_k, L = -A_h  =>  floor = max|(L - D G) phi|")
    for N in NS:
        h = 1.0 / N
        X, Y = nodes(N)
        C = np.cos(PI * X) * np.cos(PI * Y)
        s = N * math.sin(PI / N)
        r0 = 2 * PI * s
        floor = 2 * PI * s * math.sin(PI / (2 * N)) ** 2
        mu = math.cos(PI / N)
        Kf = math.ceil(math.log(TOL / r0) / math.log(mu))
        R = res[N]
        phi = R["phi"]
        ident = np.max(np.abs(R["dK"] - (-(R["u"] * 0 + (-div_h(R["u"], R["v"], h)) - A5(phi, h))
                                          - A5(phi, h) - DG(phi, h))))
        # direct form of the identity: div u_K = -r_K - (A5 + DG) phi_K
        rK = -div_h(R["u"], R["v"], h) - A5(phi, h)
        ident2 = np.max(np.abs(R["dK"] - (-rK - A5(phi, h) - DG(phi, h))))
        shape = np.max(np.abs(R["dK"] + floor * C))
        curve = max(abs(d - 2 * PI * s * (math.sin(PI / (2 * N)) ** 2 + mu ** k * math.cos(PI / (2 * N)) ** 2)) / d
                    for _, k, _, d in R["rows"])
        rcurve = max(abs(r - r0 * mu ** k) / r for _, k, r, _ in R["rows"] if r > 1e-6)
        us, vs = u_sol(N)
        dus = float(np.max(np.abs(div_h(us, vs, h))))
        uerr = max(float(np.max(np.abs(R["uK"] - us))), float(np.max(np.abs(R["vK"] - vs))))
        perr = float(np.max(np.abs((phi - phi.mean()) - (C - C.mean()))))
        print(f"N={N}: K={R['K']} vs single-mode formula {Kf}; r0 {R['rows'][0][2]:.10e} vs 2 pi N sin(pi/N) {r0:.10e}")
        print(f"       floor {R['d']:.10e} vs 2 pi N sin(pi/N) sin^2(pi/2N) {floor:.10e}"
              f"  (~ pi^4 h^2/2 = {PI**4 * h * h / 2:.6e})")
        print(f"       identity residuals {ident:.2e} / {ident2:.2e}; max|div u_K + floor*C| {shape:.2e}; "
              f"curve rel dev {curve:.2e}; residual-curve rel dev {rcurve:.2e}")
        print(f"       max|div_h u_s| {dus:.2e}; max|u_K - u_s| {uerr:.6e}; max|phi - psi| (means removed) {perr:.6e}")
    for a, b in zip(NS, NS[1:]):
        print(f"floor ratio N={a}/{b}: {res[a]['d'] / res[b]['d']:.6f}")

    # checkerboard modes are invisible to grad_h (null space of D G), N = 16
    N = 16
    h = 1.0 / N
    i = np.arange(N + 1)
    for name, m in (("(-1)^i", np.outer((-1.0) ** i, np.ones(N + 1))),
                    ("(-1)^j", np.outer(np.ones(N + 1), (-1.0) ** i)),
                    ("(-1)^(i+j)", np.outer((-1.0) ** i, (-1.0) ** i))):
        gx, gy = grad_h(m, h)
        print(f"grad_h of {name}: max {max(np.max(np.abs(gx)), np.max(np.abs(gy))):.1e}; "
              f"A_h of it: max {np.max(np.abs(A5(m, h))):.3e}")
    if "noplot" not in sys.argv[1:]:
        plot(rows_all)
    print(f"done in {time.time() - t0:.1f}s")


# ---------------- plot (reference palette: ordinal blue ramp, light surface) ----------------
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


def plot(rows):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4), dpi=150, facecolor=SURFACE, sharey=True)
    fig.subplots_adjust(left=0.075, right=0.925, top=0.76, bottom=0.15, wspace=0.12)
    titles = {
        2: r"Poisson residual   max $|r|$,   $r = f - A_h\,\varphi_k$",
        3: r"Divergence after the correction   max $|\nabla_h\cdot\mathbf{u}_k|$",
    }
    for ax, col in zip(axes, (2, 3)):
        style(ax)
        for N in NS:
            pts = [(rec[1] / N**2, rec[col]) for rec in rows if rec[0] == N]
            ax.plot([p[0] for p in pts], [p[1] for p in pts], color=RAMP[N], linewidth=1.5,
                    solid_capstyle="round", solid_joinstyle="round", label=f"N = {N}")
        ax.axhline(TOL, color=MUTED, linewidth=0.8)
        ax.set_yscale("log")
        ax.set_ylim(1e-9, 1e2)
        ax.set_xlim(0, 4.6)
        ax.set_xlabel(r"Jacobi sweeps   $k\,/\,N^2$", fontsize=9.5, color=INK2)
        ax.set_title(titles[col], fontsize=10.5, color=INK, loc="left", pad=10)
    axes[0].set_ylabel("max over all (N+1)² nodes", fontsize=9.5, color=INK2)
    axes[0].text(0.06, TOL * 1.7, "tol = 1e-8", fontsize=8.5, color=MUTED, va="bottom")
    for N in NS:
        last = [rec for rec in rows if rec[0] == N][-1]
        axes[1].annotate(f"N = {N}", (last[1] / N**2, last[3]), xytext=(6, 0),
                         textcoords="offset points", fontsize=8.5, color=INK2, va="center",
                         annotation_clip=False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=4, frameon=False, fontsize=9,
               labelcolor=INK2, bbox_to_anchor=(0.925, 0.885))
    fig.text(0.075, 0.935,
             r"Projection on the 01 node grid:   solve $A_h\,\varphi = -\nabla_h\cdot\mathbf{u}^*$,"
             r"   then   $\mathbf{u} = \mathbf{u}^* - \nabla_h\varphi$",
             fontsize=12.5, color=INK, va="bottom")
    fig.text(0.075, 0.895,
             "Jacobi from φ = 0, FP64, residual checked before each sweep, stop at max|r| < 1e-8 (all as in 01)",
             fontsize=9.5, color=INK2, va="bottom")
    fig.text(0.075, 0.015,
             "Both panels share the y-axis. x-axis: sweeps divided by N², so the four grids fit on one axis.",
             fontsize=9, color=MUTED, va="bottom")
    fig.savefig(OUT / "phenomenon.png", facecolor=SURFACE)
    plt.close(fig)


def plot_only():
    rows = []
    with open(OUT / "data.csv", encoding="utf-8") as fh:
        for rec in csv.DictReader(fh):
            rows.append((int(rec["N"]), int(rec["k"]), float(rec["max_abs_residual"]),
                         float(rec["max_abs_div"])))
    plot(rows)


if __name__ == "__main__":
    if "plot" in sys.argv[1:]:
        plot_only()
    else:
        main()
