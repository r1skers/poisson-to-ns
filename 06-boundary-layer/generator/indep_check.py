# Independent re-implementation of puzzle 06 from the README text only (no import of gen_and_plot.py).
import numpy as np

eps = 0.01


def u_exact(x):
    return (np.exp((x - 1) / eps) - np.exp(-1 / eps)) / (1 - np.exp(-1 / eps))


def run(N, scheme):
    h = 1.0 / N
    A = np.zeros((N + 1, N + 1))
    b = np.zeros(N + 1)
    A[0, 0] = A[N, N] = 1.0
    b[N] = 1.0
    for j in range(1, N):
        A[j, j - 1] += -eps / h**2
        A[j, j] += 2 * eps / h**2
        A[j, j + 1] += -eps / h**2
        if scheme == "central":
            A[j, j + 1] += 1 / (2 * h)
            A[j, j - 1] += -1 / (2 * h)
        else:
            A[j, j] += 1 / h
            A[j, j - 1] += -1 / h
    u = np.linalg.solve(A, b)
    x = np.arange(N + 1) * h
    return np.max(np.abs(u - u_exact(x))), u.min()


for N in (10, 20, 40, 50, 80, 640):
    ec, mc = run(N, "central")
    eu, mu = run(N, "upwind")
    print(f"N={N}: central err {ec:.3e} min {mc:.3e} | upwind err {eu:.3e} min {mu:.3e}")
