# 原始实现由用户编写，Codex 修正输入、精度、停步和底值统计，并编写对照表和绘图。
from pathlib import Path

import numpy as np

def div(u, v, h):
    return (u[1:, :] - u[:-1, :]) / h + (v[:, 1:] - v[:, :-1]) / h

def neighbor_sum(phi):
    p = np.pad(phi, 1, mode="symmetric")
    return p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:]

def lap(phi, h):
    return (neighbor_sum(phi) - 4 * phi) / h**2

def grad(phi, h):
    N = phi.shape[0]
    gx = np.zeros((N + 1, N), dtype=phi.dtype)
    gy = np.zeros((N, N + 1), dtype=phi.dtype)
    gx[1:N, :] = (phi[1:, :] - phi[:-1, :]) / h
    gy[:, 1:N] = (phi[:, 1:] - phi[:, :-1]) / h
    return gx, gy

def q(s):
    return s * s * (1 - s) * (1 - s)

def q_prime(s):
    return 2 * s * (1 - s) * (1 - 2 * s)

def build_u_star(N):
    h = 1.0 / N
    edges = np.arange(N + 1, dtype=np.float64) * h
    centers = (np.arange(N, dtype=np.float64) + 0.5) * h
    Xu, Yu = np.meshgrid(edges, centers, indexing="ij")
    Xv, Yv = np.meshgrid(centers, edges, indexing="ij")

    us_u = 256 * q(Xu) * q_prime(Yu)
    us_v = -256 * q_prime(Xv) * q(Yv)
    dpsi_dx = 256 * q_prime(Xu) * q(Yu)
    dpsi_dy = 256 * q(Xv) * q_prime(Yv)
    ust = us_u + dpsi_dx
    vst = us_v + dpsi_dy
    ust[0, :] = 0.0
    ust[N, :] = 0.0
    vst[:, 0] = 0.0
    vst[:, N] = 0.0

    return h, us_u, us_v, ust, vst

def run_cg(N, precision='float64', tol=1e-8, maxsteps=None):
    h, us_u, us_v, ust, vst = build_u_star(N)
    dt = np.float64 if precision == 'float64' else np.float32
    hd = dt(h)
    ust = ust.astype(dt); vst = vst.astype(dt)
    ref_u,ref_v = us_u,us_v

    b = -div(ust, vst, hd)
    x = np.zeros_like(b)
    r = b.copy()
    p = r.copy()
    rr = np.sum(r * r)

    if maxsteps is None:
        maxsteps = 10 * N if precision == 'float32' else 20000

    records = []
    for k in range(maxsteps + 1):
        gx, gy = grad(x, hd)
        uk = ust - gx
        vk = vst - gy
        divk = div(uk, vk, hd)
        u64 = uk.astype(np.float64)
        v64 = vk.astype(np.float64)
        verr = max(np.max(np.abs(u64 - ref_u)), np.max(np.abs(v64 - ref_v)))
        max_abs_r = float(np.max(np.abs(r)))
        records.append((k, max_abs_r, float(np.max(np.abs(divk))), float(verr)))
        if precision == 'float64' and max_abs_r < tol:
            break
        if k == maxsteps:
            break

        q_ = -lap(p, hd)
        alpha = rr / np.sum(p * q_)
        x = x + alpha * p
        r = r - alpha * q_
        rn = np.sum(r * r)
        p = r + (rn / rr) * p
        rr = rn
    return records


def plot_fp64(fp64_runs, path):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(11, 4.5), layout="constrained")
    iteration, refinement = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.6, 1]})
    velocity_color = "#165ba8"
    divergence_color = "#b74d21"

    trace, k_star = fp64_runs[128]
    steps, _, divergence, velocity_error = zip(*trace)
    K = steps[-1]
    iteration.axvspan(k_star, K, color="#e8eff8", zorder=0)
    iteration.semilogy(steps, velocity_error, color=velocity_color, lw=2.2,
                       label="Max. velocity error")
    iteration.semilogy(steps, divergence, color=divergence_color, lw=1.8,
                       label="Max. absolute divergence")
    for step, label, offset, alignment in (
        (k_star, fr"$k^* = {k_star}$", 5, "left"),
        (K, fr"$K = {K}$", -5, "right"),
    ):
        iteration.axvline(step, color="#66758a", ls="--", lw=1)
        iteration.annotate(label, (step, 0.67), xycoords=("data", "axes fraction"),
                           xytext=(offset, 0), textcoords="offset points", ha=alignment)
        iteration.scatter(step, velocity_error[step], color=velocity_color, s=24, zorder=4)
    iteration.set(xlim=(0, K * 1.06), xlabel="CG step $k$", ylabel="Magnitude",
                  title="FP64 iteration, $N=128$")
    iteration.legend(loc="upper right", frameon=False)

    sizes = np.array(sorted(fp64_runs))
    floors = np.array([fp64_runs[size][0][-1][3] for size in sizes])
    refinement.set(xscale="log", yscale="log", xlabel="Cells per side $N$",
                   ylabel="Max. velocity error at $K$", title="FP64 velocity error floor")
    refinement.plot(sizes, floors[-1] * (sizes[-1] / sizes)**2,
                    color="#717b8a", ls="--", lw=1.4, label=r"$N^{-2}$ guide")
    refinement.plot(sizes, floors, "o", color=velocity_color, ms=6, label="Measured")
    refinement.set_xticks(sizes, labels=[str(size) for size in sizes])
    refinement.set_xticks([], minor=True)
    refinement.legend(loc="upper right", frameon=False)

    for axis in (iteration, refinement):
        axis.set_axisbelow(True)
        axis.grid(axis="y", color="#e2e6ed", lw=0.8)
        axis.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=155)


def main():
    print(
        "| N | FP64 K | FP64 速度误差底 | k* | k* 时的最大绝对散度 "
        "| FP32 最小速度误差 | FP32 最低的最大绝对散度 |"
    )
    print("|---:|---:|---:|---:|---:|---:|---:|", flush=True)

    fp64_runs = {}
    for N in (32, 64, 128, 256):
        fp64 = run_cg(N, 'float64')
        K, _, _, bottom = fp64[-1]
        k_star, _, div_at_k_star, _ = next(
            row for row in fp64 if row[3] <= 1.1 * bottom
        )
        fp64_runs[N] = (fp64, k_star)

        fp32 = run_cg(N, 'float32')
        min_vel_err = min(vel_err for _, _, _, vel_err in fp32)
        min_div = min(divergence for _, _, divergence, _ in fp32)
        print(
            f"| {N} | {K} | {bottom:.3e} | {k_star} | {div_at_k_star:.2e} "
            f"| {min_vel_err:.3e} | {min_div:.2e} |",
            flush=True,
        )
    plot_fp64(fp64_runs, Path(__file__).with_name("fp64_plateau.png"))


if __name__ == "__main__":
    main()
