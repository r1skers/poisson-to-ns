import numpy as np
import matplotlib.pyplot as plt


def advection_ring(N, scheme="upwind", nu=0.5):
    h = 1.0 / N
    x = np.arange(N) * h
    u = np.where((x >= 0.25) & (x < 0.75), 1.0, 0.0)
    u0 = u.copy()

    for n in range(round(N / nu)):             # 一圈
        if scheme == "upwind":
            u = u - nu * (u - np.roll(u, 1))
        elif scheme == "lw":
            u = (nu * (1 + nu) / 2 * np.roll(u, 1)
                 + (1 - nu**2) * u
                 - nu * (1 - nu) / 2 * np.roll(u, -1))
        else:
            raise ValueError(scheme)

    return x, u0, u, u.max(), u.min(), h * np.sum(np.abs(u - u0))

'''
def advection_ring_limited(N, nu=0.5):
    h = 1.0 / N
    x = np.arange(N) * h
    u = np.where((x >= 0.25) & (x < 0.75), 1.0, 0.0)
    u0 = u.copy()

    for n in range(round(N / nu)):             # 一圈
        # 当前局部差
        dl = u - np.roll(u, 1)                 # Δ^-_j = u_j - u_{j-1}
        dr = np.roll(u, -1) - u                # Δ^+_j = u_{j+1} - u_j

        # 判据：同号才开 LW，否则退回迎风（硬 if 版）
        phi = np.where(dl * dr > 0.0, 1.0, 0.0)

        # 界面通量：F_{j+1/2} = F_upwind + phi * (F_LW - F_upwind)
        F_right = u + 0.5 * (1 - nu) * phi * dr
        F_left = np.roll(F_right, 1)           # F_{j-1/2}

        # 用通量差更新
        u = u - nu * (F_right - F_left)

    return x, u0, u, u.max(), u.min(), h * np.sum(np.abs(u - u0))
'''
def advection_ring_limited(N, nu=0.5):
    h = 1.0 / N
    x = np.arange(N) * h
    u = np.where((x >= 0.25) & (x < 0.75), 1.0, 0.0)
    u0 = u.copy()

    for n in range(round(N / nu)):             # 一圈
        dl = u - np.roll(u, 1)                 # Δ^-_j = u_j - u_{j-1}
        dr = np.roll(u, -1) - u                # Δ^+_j = u_{j+1} - u_j

        # r = dl/dr，只在同号且 dr 不为 0 时算
        pos = dl * dr > 0.0
        r = np.zeros_like(u)
        r[pos] = dl[pos] / dr[pos]

        # van Leer：r<=0 一律 0（迎风），r>0 用 2r/(1+r)
        phi = np.zeros_like(u)
        phi[pos] = 2.0 * r[pos] / (1.0 + r[pos])

        # 界面通量 F_{j+1/2} = F_U + phi*(F_LW - F_U)
        F_right = u + 0.5 * (1 - nu) * phi * dr
        F_left = np.roll(F_right, 1)           # F_{j-1/2}

        u = u - nu * (F_right - F_left)

    return x, u0, u, u.max(), u.min(), h * np.sum(np.abs(u - u0))


# ---------- 对照 ----------
N = 256
Ns = [128, 256, 512, 1024]

up_results = {n: advection_ring(n, "upwind") for n in Ns}
lw_results = {n: advection_ring(n, "lw") for n in Ns}
lim_results = {n: advection_ring_limited(n) for n in Ns}

print(f"{'N':>5} | {'up max':>8} {'min':>8} {'err':>8} "
      f"| {'LW max':>8} {'min':>8} {'err':>8} "
      f"| {'lim max':>8} {'min':>8} {'err':>8}")
for n in Ns:
    *_, umax, umin, err = up_results[n]
    *_, lmax, lmin, lerr = lw_results[n]
    *_, mmax, mmin, merr = lim_results[n]
    print(f"{n:5d} | {umax:8.4f} {umin:8.4f} {err:8.4f} "
          f"| {lmax:8.4f} {lmin:8.4f} {lerr:8.4f} "
          f"| {mmax:8.4f} {mmin:8.4f} {merr:8.4f}")

# 取 N=256 的剖面
x, u0, uu = up_results[N][:3]
_, _, ul = lw_results[N][:3]
_, _, um = lim_results[N][:3]

fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)

ax = axes[0, 0]
ax.step(x, u0, where="post", color="0.6", lw=1, label="exact")
ax.plot(x, uu, color="C0", label="upwind")
ax.plot(x, ul, color="C1", label="LW")
ax.plot(x, um, color="C3", label="limited")
ax.axhline(1, color="0.85", lw=0.8); ax.axhline(0, color="0.85", lw=0.8)
ax.set_title(f"N={N}, after one revolution"); ax.legend()

ax = axes[0, 1]
m = (x > 0.2) & (x < 0.3)
ax.step(x[m], u0[m], where="post", color="0.6", lw=1)
ax.plot(x[m], uu[m], "o-", ms=3, color="C0", label="upwind")
ax.plot(x[m], ul[m], "o-", ms=3, color="C1", label="LW")
ax.plot(x[m], um[m], "o-", ms=3, color="C3", label="limited")
ax.set_title("zoom near x = 0.25 (dots = grid nodes)"); ax.legend()

ax = axes[1, 0]
zoom_left, zoom_right = 0.62, 0.81
ax.step([zoom_left, 0.75, zoom_right], [1, 0, 0], where="post",
        color="0.6", lw=1, label="exact")
for n, color in [(256, "C1"), (512, "C2"), (1024, "C4")]:
    x_n, _, u_lw = lw_results[n][:3]
    ax.plot(x_n, u_lw, color=color, label=f"LW N={n}")
for n, color in [(256, "C3"), (512, "C5"), (1024, "C6")]:
    x_n, _, u_lim = lim_results[n][:3]
    ax.plot(x_n, u_lim, "--", color=color, label=f"lim N={n}")
ax.set(xlim=(zoom_left, zoom_right), xlabel="x", ylabel="u",
       title="near x = 0.75")
ax.legend(loc="lower left", ncol=2, fontsize=8)

ax = axes[1, 1]
ax.plot(Ns, [lw_results[n][3] for n in Ns], "o-", color="C1", label="LW max")
ax.plot(Ns, [up_results[n][3] for n in Ns], "o-", color="C0", label="upwind max")
ax.plot(Ns, [lim_results[n][3] for n in Ns], "o-", color="C3", label="limited max")
ax.set_xscale("log", base=2)
ax.set_title("max after one revolution vs N"); ax.legend()

fig.savefig("square_wave.png", dpi=130)
plt.show()