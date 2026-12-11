# Independent re-implementation of puzzle 07 from the README text only (no import of gen_and_plot.py).
import numpy as np


def run(N, form, uL=2.0, uR=1.0):
    h = 1.0 / N
    x = np.arange(N + 1) * h
    u = np.where(x < 0.25, uL, uR)
    dt = 0.5 * h / uL
    lam = dt / h
    for n in range(round(0.4 / dt)):
        um, uj = u[:-1], u[1:]
        if form == "A":
            new = uj - lam * (uj * uj - um * um) / 2
        else:
            new = uj - lam * uj * (uj - um)
        u = np.concatenate([[uL], new])
    mid = 0.5 * (uL + uR)
    j = [k for k in range(N) if u[k] >= mid and u[k + 1] < mid][-1]
    return x[j] + (u[j] - mid) / (u[j] - u[j + 1]) * h


for N in (50, 100, 200, 400, 800, 1600):
    print(f"N={N}: A {run(N, 'A'):.4f}  B {run(N, 'B'):.4f}")
