# 显式推进核心由用户编写。Codex 补充了 Bessel 真解、精度参数和基线对照。
import numpy as np
import matplotlib.pyplot as plt
import time

import scipy

PI = np.pi

def build_T(N):
    h = 1.0 / N
    idx = np.arange(N + 1)
    X, Y = np.meshgrid(idx * h, idx * h, indexing="ij")
    T = np.exp(np.cos(PI * X) + np.cos(PI * Y) - 2.0)
    return T


def neighbors_sum(T):
    Tpad = np.pad(T, 1, mode="reflect")
    return (
        Tpad[:-2, 1:-1] +   
        Tpad[2:,  1:-1] +   
        Tpad[1:-1, :-2] +   
        Tpad[1:-1, 2:]    
    )

def A_h(phi, h):
    return (4 * phi - neighbors_sum(phi)) / (h * h)

def Build_Bessel(N, t):
    h = 1.0 / N
    x = np.arange(N + 1) * h
    u = np.full_like(x, scipy.special.iv(0, 1.0))

    for m in range(1, 21):
        omega = m * PI
        u += (
            2 * scipy.special.iv(m, 1.0)
            * np.exp(-omega**2 * t)
            * np.cos(omega * x)
        )

    u *= np.exp(-1.0)
    return np.outer(u, u)

def solve(N, r, iter_max=100, tol=10, *, dtype=np.float32):
    T = build_T(N).astype(dtype)
    h = 1.0 / N
    dt = r * h * h
    for k in range(iter_max):
        T_new = T - dt * A_h(T, h)
        assert T_new.dtype == T.dtype, T_new.dtype
        if np.max(np.abs(T_new)) > tol:
            return T_new, k + 1
        T = T_new
    return T, None

if __name__ == "__main__":
    r = 0.2
    N = 128
    t_end = 0.1
    h = 1.0 / N
    dt = r * h * h
    iter_max = round(t_end / dt)

    t0 = time.perf_counter()
    T, k = solve(N, r, iter_max=iter_max, dtype=np.float64)
    t1 = time.perf_counter()

    steps_done = iter_max if k is None else k
    t_done = steps_done * dt
    print(f"N={N}, r={r}, dtype={T.dtype}, steps={steps_done}, t={t_done:.8g}, k={k}")
    print(f"Time: {t1 - t0:.2e} s")
    print(f"max|T|={np.max(np.abs(T)):.2e}")

    if k is None:
        T_exact = Build_Bessel(N, t_done)
        print(f"Exact corner: {T_exact[0, 0]:.10f}")
        print(f"Exact center: {T_exact[N // 2, N // 2]:.10f}")
        max_abs_error = np.max(np.abs(T - T_exact))
        print(f"max|T - T_exact|={max_abs_error:.9e}")
'''
plt.figure(figsize=(12, 8))
for i, N in enumerate([16, 32, 64, 128]):
    T, k = solve(N, r)
    plt.subplot(2, 2, i + 1)
    plt.imshow(T, origin="lower", extent=[0, 1, 0, 1], cmap="hot")
    plt.colorbar()
    plt.title(f"N={N}, k={k}")
plt.tight_layout()
plt.show()
'''

