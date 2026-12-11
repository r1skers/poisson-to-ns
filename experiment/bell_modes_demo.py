"""
Bell-shaped error under Jacobi vs CG, seen in two coordinate systems:
  - physical space : error value in each room j
  - mode space     : coefficient on each sine mode (eigenvector of A)

Problem: A u = b with A = tridiag(-1, 2, -1), b = 0, so the exact solution is 0
and the iterate x itself IS the error.

Run:  python bell_modes_demo.py
Tweak: N, WIDTH, STEPS below.
"""
import numpy as np
import matplotlib.pyplot as plt

N = 31          # number of rooms (interior grid points)
WIDTH = 0.08    # bell width (fraction of domain); try 0.02 for a spike
STEPS = [0, 1, 2, 4, 8]

# ---- matrix and its modes -------------------------------------------------
A = 2 * np.eye(N) - np.eye(N, k=1) - np.eye(N, k=-1)
j = np.arange(1, N + 1)
k = np.arange(1, N + 1)
V = np.sqrt(2 / (N + 1)) * np.sin(np.outer(j, k) * np.pi / (N + 1))  # columns = modes
lam = 2 - 2 * np.cos(k * np.pi / (N + 1))                             # eigenvalues

def to_modes(e):
    return V.T @ e

# ---- initial bell-shaped error ---------------------------------------------
xs = j / (N + 1)
e0 = np.exp(-((xs - 0.5) / WIDTH) ** 2)

# ---- iterations ------------------------------------------------------------
def jacobi(x, n):
    for _ in range(n):
        x = x - (A @ x) / 2          # x + D^{-1}(b - A x), D = 2I, b = 0
    return x

def cg(x, n):
    r = -A @ x
    d = r.copy()
    for _ in range(n):
        rr = r @ r
        if rr < 1e-28:
            break
        Ad = A @ d
        a = rr / (d @ Ad)
        x = x + a * d
        r = r - a * Ad
        d = r + (r @ r) / rr * d
    return x

methods = {"Jacobi": jacobi, "CG": cg}

# ---- plot -----------------------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(11, 7))
cmap = plt.get_cmap("viridis")
for row, (name, step) in enumerate(methods.items()):
    axP, axM = axes[row]
    for i, n in enumerate(STEPS):
        e = step(e0.copy(), n)
        c = cmap(i / (len(STEPS) - 1))
        axP.plot(j, e, "-o", ms=3, color=c, label=f"step {n}")
        cm = np.abs(to_modes(e))
        keep = cm > 1e-12                      # symmetric bell: even modes are exactly 0
        axM.semilogy(k[keep], cm[keep], "o-", ms=3, lw=1, color=c)
    axP.set_title(f"{name}: error in physical space (rooms)")
    axP.set_xlabel("room j")
    axP.axhline(0, color="gray", lw=0.5)
    axP.legend(fontsize=8)
    axM.set_title(f"{name}: |coefficient| on each mode")
    axM.set_xlabel("mode k  (low freq → high freq)")
    axM.set_ylim(1e-8, 10)

# Jacobi per-mode multiplier, for reference
axes[0, 1].twinx().plot(k, 1 - lam / 2, "r--", lw=1)
axes[0, 1].text(0.98, 0.02, "red dashed: Jacobi factor 1-λ/2 (right axis)",
                transform=axes[0, 1].transAxes, ha="right", fontsize=8, color="r")

fig.tight_layout()
fig.savefig("bell_modes_demo.png", dpi=130)
print("saved bell_modes_demo.png")
