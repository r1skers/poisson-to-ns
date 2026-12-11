# 沿用课题1的代码
import numpy as np
import csv
from pathlib import Path

DATA_CSV = Path(__file__).resolve().parent / "data.csv"

PI = np.pi

def build_u_star(N):   # 构造u*, v*
    h = 1.0 / N
    idx = np.arange(N + 1, dtype=np.float64)
    X, Y = np.meshgrid(idx * h, idx * h, indexing="ij")

    u_star = (
        2 * PI * np.sin(2 * PI * X) * np.cos(2 * PI * Y)
        - PI * np.sin(PI * X) * np.cos(PI * Y)
    )
    v_star = (
        -2 * PI * np.cos(2 * PI * X) * np.sin(2 * PI * Y)
        - PI * np.cos(PI * X) * np.sin(PI * Y)
    )

    u_star[0, :]  = 0.0
    u_star[N, :]  = 0.0
    v_star[:, 0]  = 0.0
    v_star[:, N]  = 0.0

    return u_star.astype(np.float64), v_star.astype(np.float64)

def divergence(u, v, h):    # 奇镜像
    N = u.shape[0] -1
    div = np.empty_like(u,dtype=np.float64)

    for i in range(N + 1):
        for j in range(N + 1):
            u_ip1 = u[i + 1, j] if i < N else -u[N - 1, j]
            u_im1 = u[i - 1, j] if i > 0 else -u[1, j]

            v_jp1 = v[i, j + 1] if j < N else -v[i, N - 1]
            v_jm1 = v[i, j - 1] if j > 0 else -v[i, 1]

            div[i, j] = (u_ip1 - u_im1 + v_jp1 - v_jm1) / (2 * h)
    return div

def build_F(N, u_star, v_star):    # 源项 $f = -\nabla_h\cdot\mathbf u^*$
    return -divergence(u_star, v_star, 1.0 / N)

def A_h(phi, h):
    S = neighbor_sum(phi)
    return (4 * phi - S) / (h * h)

def neighbor_sum(phi):
    phi_pad = np.pad(phi, 1, mode="reflect")
    S = (
        phi_pad[:-2, 1:-1] +   # phi_{i-1,j}
        phi_pad[2:,  1:-1] +   # phi_{i+1,j}
        phi_pad[1:-1, :-2] +   # phi_{i,j-1}
        phi_pad[1:-1, 2:]      # phi_{i,j+1}
    )
    return S

def jacobi_step(phi, F, h):
    S = neighbor_sum(phi)
    return (S + h * h * F) / 4.0

def gradient(phi, h):
    p = np.pad(phi, 1, mode="reflect")
    phix = (p[2:, 1:-1] - p[:-2, 1:-1]) / (2.0 * h)
    phiy = (p[1:-1, 2:] - p[1:-1, :-2]) / (2.0 * h)
    return phix, phiy

def solve_projection(N, tol=1e-8, max_iter=200000):
    h = 1.0 / N
    u_star, v_star = build_u_star(N)
    f = build_F(N, u_star, v_star)

    phi = np.zeros((N + 1, N + 1), dtype=np.float64)

    records = []    # 每轮 (k, res, divmax)

    for k in range(max_iter + 1):
        # 1. Poisson 残差
        r = f - A_h(phi, h)
        res = float(np.max(np.abs(r)))

        # 2-6. 核心循环:修正速度的散度
        phix, phiy = gradient(phi, h)
        u_corr = u_star - phix
        v_corr = v_star - phiy
        div_u = divergence(u_corr, v_corr, h)
        divmax = float(np.max(np.abs(div_u)))

        records.append((k, res, divmax))

        # 8. 停止判断
        if res < tol or k == max_iter:
            K = k
            break

        # 9. 更新
        phi = jacobi_step(phi, f, h)

    return {
        "K": K,
        "phi": phi,
        "u": u_corr,
        "v": v_corr,
        "records": records,
        "residual": res,
        "divergence_max": divmax,
    }