# Independent re-implementation from the 02 README text only (not importing the generator).
import numpy as np

def run(N, tol=1e-8, cap=200_000):
    h = 1.0 / N
    x = np.arange(N + 1) * h
    X, Y = np.meshgrid(x, x, indexing="ij")
    pi = np.pi
    u = 2*pi*np.sin(2*pi*X)*np.cos(2*pi*Y) - pi*np.sin(pi*X)*np.cos(pi*Y)
    v = -2*pi*np.cos(2*pi*X)*np.sin(2*pi*Y) - pi*np.cos(pi*X)*np.sin(pi*Y)
    u[[0, -1], :] = 0.0
    v[:, [0, -1]] = 0.0

    def div(a, b):
        A = np.concatenate([-a[1:2], a, -a[-2:-1]], axis=0)        # odd mirror in x
        B = np.concatenate([-b[:, 1:2], b, -b[:, -2:-1]], axis=1)  # odd mirror in y
        return (A[2:] - A[:-2]) / (2*h) + (B[:, 2:] - B[:, :-2]) / (2*h)

    def grad(p):
        P = np.pad(p, 1, mode="reflect")                           # even mirror
        return (P[2:, 1:-1] - P[:-2, 1:-1]) / (2*h), (P[1:-1, 2:] - P[1:-1, :-2]) / (2*h)

    f = -div(u, v)
    p = np.zeros_like(f)
    k = 0
    while True:
        P = np.pad(p, 1, mode="reflect")
        S = P[2:, 1:-1] + P[:-2, 1:-1] + P[1:-1, 2:] + P[1:-1, :-2]
        r = f - (4*p - S) / h**2
        if np.abs(r).max() < tol or k == cap:
            break
        p = (S + h**2 * f) / 4
        k += 1
    gx, gy = grad(p)
    return k, np.abs(r).max(), np.abs(div(u - gx, v - gy)).max(), np.abs(f).max()

for N in (16, 32, 64, 128):
    K, r, d, f0 = run(N)
    print(f"N={N}: K={K} max|r|={r:.6e} max|div u_K|={d:.6e} max|div u*|={f0:.6e}")
