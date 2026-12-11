# Independent re-implementation of puzzle 05 from the README text only (no import of gen_and_plot.py).
import numpy as np


def run(N, nu, steps=None, thr=None):
    h = 1.0 / N
    x = np.arange(N) * h
    u = np.exp(-(x - 0.5) ** 2 / (2 * 0.05 ** 2))
    u0 = u.copy()
    M = round(N / nu) if steps is None else steps
    for n in range(M):
        if thr is not None and np.max(np.abs(u)) > thr:
            return n, u0, u
        u = u - nu * (u - np.roll(u, 1))
    return M, u0, u


for N, nu in [(64, 0.8), (128, 0.5), (256, 0.2), (512, 0.1), (128, 1.0), (64, 1.0)]:
    M, u0, u = run(N, nu)
    print(f"N={N} nu={nu}: M={M} peak={u.max():.6f} max|u-u0|={np.max(np.abs(u - u0)):.2e}")
for N in (128, 256, 512):
    K, _, _ = run(N, 1.05, steps=200_000, thr=10)
    print(f"nu=1.05 N={N}: K={K}")
