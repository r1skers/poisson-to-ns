# Independent re-implementation of puzzle 04 from the README text only (no import of gen_and_plot.py).
import numpy as np
from scipy.special import iv


def A_h(T, h):
    P = np.pad(T, 1, mode="reflect")
    nb = P[:-2, 1:-1] + P[2:, 1:-1] + P[1:-1, :-2] + P[1:-1, 2:]   # i-1, i+1, j-1, j+1
    return (4 * T - nb) / (h * h)


def stop_step(N, r, cap=200_000):
    h = 1.0 / N
    x = np.arange(N + 1) * h
    X, Y = np.meshgrid(x, x, indexing="ij")
    T = np.exp(np.cos(np.pi * X) + np.cos(np.pi * Y) - 2.0)
    dt = r * h * h
    for n in range(cap + 1):
        if np.max(np.abs(T)) > 10:
            return n
        T = T - dt * A_h(T, h)
    return None


for N, r in [(16, 0.26), (32, 0.5), (64, 0.3), (128, 0.27), (128, 0.251), (32, 0.25)]:
    print(f"N={N} r={r}: K={stop_step(N, r)}", flush=True)


def u(x, t):
    s = iv(0, 1.0) + sum(2 * iv(k, 1.0) * np.exp(-(k * np.pi) ** 2 * t) * np.cos(k * np.pi * x)
                         for k in range(1, 21))
    return np.exp(-1.0) * s


print(f"T(0,0,0.1) = {u(0.0, 0.1) ** 2:.10f}, T(1/2,1/2,0.1) = {u(0.5, 0.1) ** 2:.10f}")
