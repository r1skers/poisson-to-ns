# 2026-11-03 Codex：运行和报告加权 CG 的四种写法；CG 更新由用户编写。
import argparse
import os
import sys
import time

import numpy as np

from conjugate_gradient import A_h_a, A_h_c, build_F, cg_solve


def projected_source(f):
    w = np.ones_like(f)
    w[0, :] *= 0.5
    w[-1, :] *= 0.5
    w[:, 0] *= 0.5
    w[:, -1] *= 0.5
    return f - np.sum(w * f) / np.sum(w)


def main():
    parser = argparse.ArgumentParser(description="比较加权 CG 的 a/b/c/d 写法")
    parser.add_argument("--n", type=int, nargs="+", default=[16, 32, 64, 128], help="网格等分数")
    parser.add_argument("--variants", nargs="+", choices=["a", "b", "c", "d"],
                        default=["a", "b", "c", "d"])
    parser.add_argument("--tol", type=float, default=1e-8)
    parser.add_argument("--max-iter", type=int, default=200000)
    args = parser.parse_args()
    if any(n < 2 for n in args.n) or not np.isfinite(args.tol) or args.tol <= 0 or args.max_iter < 0:
        parser.error("N 须至少为 2，tol 须为正且有限，max-iter 须非负")

    print(f"Python {sys.version.split()[0]}, NumPy {np.__version__}")
    print(f"OPENBLAS_NUM_THREADS={os.environ.get('OPENBLAS_NUM_THREADS', '未设置')}, "
          f"OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS', '未设置')}", flush=True)
    print("内积：a/c = np.sum(u*v*w)，b/d = (u*w).ravel() @ v.ravel()", flush=True)
    print("用时只包含 cg_solve，重算残差在计时之外；每项仅运行一次。")
    print("N   写法    K        递推残差         重算残差         用时(s)   状态", flush=True)

    for n in args.n:
        h = 1.0 / n
        f = build_F(n, None)
        effective_f = projected_source(f)
        for variant in args.variants:
            start = time.perf_counter()
            x, k, residual = cg_solve(f, h, tol=args.tol, max_iter=args.max_iter, variant=variant)
            elapsed = time.perf_counter() - start
            apply_A = A_h_a if variant in ("a", "b") else A_h_c
            true_residual = float(np.max(np.abs(effective_f - apply_A(x, h))))
            status = "递推达标" if residual < args.tol else "到上限"
            if residual < args.tol and true_residual >= args.tol:
                status += "/重算未达标"
            print(f"{n:<4}{variant:<6}{k:<9}{residual:<17.9e}{true_residual:<17.9e}"
                  f"{elapsed:<10.4f}{status}", flush=True)


if __name__ == "__main__":
    main()
