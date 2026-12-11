from jacobi import solve_case
from conjugate_gradient import cg_solve
import numpy as np
import time

def build_W(N):
    w = np.ones((N+1, N+1), dtype=np.float64)
    w[0, :] *= 0.5
    w[-1, :] *= 0.5
    w[:, 0] *= 0.5
    w[:, -1] *= 0.5
    return w

def build_f_B(N):
    h = 1.0 / N
    idx = np.arange(N + 1, dtype=np.float64)
    X, Y = np.meshgrid(idx * h, idx * h, indexing="ij")
    f = X**2 + Y**2 - 2/3 - h**2 /3
    return f

def compare(N, tol=1e-8):
    h = 1.0 / N
    f = build_f_B(N)
    w = build_W(N)
    f = f - np.sum(w * f) / np.sum(w)   # 两者共用同一个零均值 f

    # CG
    t0 = time.perf_counter()
    x_cg, K_cg, res_cg = cg_solve(f, h, tol=tol)
    t_cg = time.perf_counter() - t0

    # Jacobi
    t0 = time.perf_counter()
    x_jac, K_jac, res_jac, _ = solve_case(N, "B_fixed", tol=tol)
    t_jac = time.perf_counter() - t0

    return {
        "N": N,
        "CG":     {"K": K_cg,  "res": res_cg,  "time": t_cg},
        "Jacobi": {"K": K_jac, "res": res_jac, "time": t_jac},
        "speedup": t_jac / t_cg,
    }

if __name__ == "__main__":
    for N in (16, 32, 64, 128):
        r = compare(N)
        print(r)
