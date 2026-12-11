# 命令行入口和 A/B 切换由 Codex 整理。
import argparse

import numpy as np

PI = np.pi

def build_uv_grid(N):
    h = 1.0 / N
    edges = np.arange(N + 1, dtype=np.float64) * h
    centers = (np.arange(N, dtype=np.float64) + 0.5) * h

    Xu, Yu = np.meshgrid(edges, centers, indexing="ij")  # (N+1, N)
    Xv, Yv = np.meshgrid(centers, edges, indexing="ij")  # (N, N+1)
    u_star = (
        2 * PI * np.sin(2 * PI * Xu) * np.cos(2 * PI * Yu)
        - PI * np.sin(PI * Xu) * np.cos(PI * Yu)
    )  # shape: (N+1, N)

    v_star = (
        -2 * PI * np.cos(2 * PI * Xv) * np.sin(2 * PI * Yv)
        - PI * np.cos(PI * Xv) * np.sin(PI * Yv)
    )  # shape: (N, N+1)

    u_star[0, :] = 0.0   # 左墙 x=0，法向
    u_star[N, :] = 0.0   # 右墙 x=1，法向
    v_star[:, 0] = 0.0   # 下墙 y=0，法向
    v_star[:, N] = 0.0   # 上墙 y=1，法向

    return h,  Xu, Yu, Xv, Yv, u_star, v_star

def divergence(u, v, h): # 散度
    return (u[1:, :] - u[:-1, :]) / h + (v[:, 1:] - v[:, :-1]) / h

def neighbor_sum_B(phi): #写法B
    p = np.pad(phi, 1, mode="symmetric")
    return p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:]

def neighbor_sum_A(phi):
    p = np.pad(phi, 1, mode="constant", constant_values=0.0)
    return p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:]


def jacobi_step(phi, f, h):
    return (neighbor_sum_B(phi) - h * h * f) / 4.0

def laplacian(phi, h):
    return (neighbor_sum_B(phi) - 4 * phi) / h**2

def gradient(phi, h):
    N = phi.shape[0]
    gx = np.zeros((N + 1, N))
    gy = np.zeros((N, N + 1))
    gx[1:N, :] = (phi[1:, :] - phi[:-1, :]) / h   # 墙上保持 0
    gy[:, 1:N] = (phi[:, 1:] - phi[:, :-1]) / h
    return gx, gy

def project_with_history(u_star, v_star, h, tol=1e-8, max_iter=200_000, *, variant="A"):
    if variant not in ("A", "B"):
        raise ValueError(f"未知的 Jacobi 写法: {variant}")

    f = divergence(u_star, v_star, h)
    phi = np.zeros_like(f)
    res_hist, div_hist = [], []

    if variant == "A":
        neighbor_count = neighbor_sum_A(np.ones(phi.shape))

    for k in range(max_iter + 1):
        r = f - laplacian(phi, h)
        gx, gy = gradient(phi, h)
        u_k, v_k = u_star - gx, v_star - gy           # 临时的 u_k，不覆盖 u_star

        res_hist.append(np.max(np.abs(r)))
        div_hist.append(np.max(np.abs(divergence(u_k, v_k, h))))

        if res_hist[-1] < tol or k == max_iter:
            return u_k, v_k, phi, k, np.array(res_hist), np.array(div_hist)

        if variant == "A":
            phi = (neighbor_sum_A(phi) - h * h * f) / neighbor_count
        else:
            phi = jacobi_step(phi, f, h)


def main():
    parser = argparse.ArgumentParser(description="运行课题 08 的交错网格投影")
    parser.add_argument(
        "--variant", choices=("A", "B"), nargs="+", default=("A",),
        help="选择 Jacobi 写法，可同时指定 A B（默认 A）",
    )
    parser.add_argument(
        "--n", type=int, nargs="+", default=(16, 32, 64, 128),
        help="指定每个方向的格子数（默认 16 32 64 128）",
    )
    args = parser.parse_args()
    if any(N < 1 for N in args.n):
        parser.error("--n 必须是正整数")

    for variant in args.variant:
        for N in args.n:
            h, _, _, _, _, u_star, v_star = build_uv_grid(N)
            _, _, _, K, res_hist, div_hist = project_with_history(
                u_star, v_star, h, variant=variant,
            )
            print(
                f"{variant} N={N}, K={K}, "
                f"res={res_hist[-1]:.3e}, div={div_hist[-1]:.3e}"
            )


if __name__ == "__main__":
    main()
