# Independent re-implementation of puzzle 08 from the README text only (no import of gen_and_plot.py).
import numpy as np

PI = np.pi


def setup(N):
    h = 1.0 / N
    u = np.zeros((N + 1, N))
    v = np.zeros((N, N + 1))
    for i in range(1, N):
        for j in range(N):
            x, y = i * h, (j + 0.5) * h
            u[i, j] = 2 * PI * np.sin(2 * PI * x) * np.cos(2 * PI * y) - PI * np.sin(PI * x) * np.cos(PI * y)
    for i in range(N):
        for j in range(1, N):
            x, y = (i + 0.5) * h, j * h
            v[i, j] = -2 * PI * np.cos(2 * PI * x) * np.sin(2 * PI * y) - PI * np.cos(PI * x) * np.sin(PI * y)
    return h, u, v


def div(u, v, h):
    return (u[1:] - u[:-1]) / h + (v[:, 1:] - v[:, :-1]) / h


def L(phi, h):
    P = np.pad(phi, 1, mode="edge")
    return (P[:-2, 1:-1] + P[2:, 1:-1] + P[1:-1, :-2] + P[1:-1, 2:] - 4 * phi) / h**2


def run(N, variant, cap=200_000):
    h, u, v = setup(N)
    f = div(u, v, h)
    phi = np.zeros((N, N))
    n = np.full((N, N), 4.0)
    n[0] -= 1; n[-1] -= 1; n[:, 0] -= 1; n[:, -1] -= 1
    for k in range(cap + 1):
        r = f - L(phi, h)
        if np.abs(r).max() < 1e-8:
            return k, np.abs(r).max()
        if k == cap:
            return None, np.abs(r).max()
        P = np.pad(phi, 1, mode="edge")
        S4 = P[:-2, 1:-1] + P[2:, 1:-1] + P[1:-1, :-2] + P[1:-1, 2:]
        if variant == "A":
            S = S4 - (4 - n) * phi          # drop the ghost contributions: neighbours that exist
            phi = (S - h * h * f) / n
        else:
            phi = (S4 - h * h * f) / 4


for N in (16, 32, 64):
    print(f"N={N}: variant B K={run(N, 'B')[0]}", flush=True)
for N in (16, 32):
    print(f"N={N}: variant A {run(N, 'A')}", flush=True)
