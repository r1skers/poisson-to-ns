# Independent re-implementation of puzzle 03 from the README text only (variants c and d).
import numpy as np

def run(N, dot, tol=1e-8, cap=200_000):
    h = 1.0 / N
    x = np.arange(N + 1) * h
    X, Y = np.meshgrid(x, x, indexing="ij")
    f = X**2 + Y**2 - 2.0 / 3.0 - h * h / 3.0

    def A_h(p):
        P = np.pad(p, 1, mode="reflect")
        nb = P[:-2, 1:-1] + P[2:, 1:-1] + P[1:-1, :-2] + P[1:-1, 2:]   # i-1, i+1, j-1, j+1
        return (4 * p - nb) / (h * h)

    xk = np.zeros_like(f); r = f.copy(); p = r.copy()
    rr = dot(r, r)
    r10 = None
    for k in range(cap + 1):
        res = np.abs(r).max()
        if k == 10:
            r10 = res
        if res < tol:
            return k, res, r10
        if k == cap:
            return None, res, r10
        q = A_h(p)
        alpha = rr / dot(p, q)
        xk = xk + alpha * p
        r = r - alpha * q
        rr_new = dot(r, r)
        beta = rr_new / rr
        p = r + beta * p
        rr = rr_new

for name, dot in (("c", lambda a, b: np.sum(a * b)), ("d", lambda a, b: a.ravel() @ b.ravel())):
    for N in (16, 64, 128):
        K, res, r10 = run(N, dot)
        print(f"{name} N={N}: K={K} last={res:.3e} max|r_10|={r10:.7e}")
