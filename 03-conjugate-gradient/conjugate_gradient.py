# 同课题1
# 2026-11-02 Codex：整理两路停止判断、残差记录及输出，提供可选的只读观察回调；CG 更新由用户编写。
# 2026-11-03 Codex：调整加权源项初始化顺序和运行入口，保留原 a/c 对照函数。
# 2026-11-03 Codex：为用户写的加权 CG 增加 a/b/c/d 的算子及内积选择。
# 2026-11-03 Claude：给加权 cg_solve 加了可选的 observer 参数，每步把 (k, r) 交给它只读记录；不传时行为不变，CG 更新没有改动。

import numpy as np
import csv
from datetime import datetime
from pathlib import Path

DATA_CSV = Path(__file__).resolve().parent / "data.csv"

PI = np.pi

def build_F(N, case):
    h = 1.0 / N
    idx = np.arange(N + 1)
    X, Y = np.meshgrid(idx * h, idx * h, indexing="ij")
    return X**2 + Y**2 - 2/3 - h**2 /3


def neighbors_sum_c(P):
    Ppad = np.pad(P, 1, mode="reflect")
    return (
        Ppad[:-2, 1:-1] +   # 左邻
        Ppad[2:,  1:-1] +   # 右邻
        Ppad[1:-1, :-2] +   # 下邻
        Ppad[1:-1, 2:]      # 上邻
    )

def neighbors_sum_a(P):
    Ppad = np.pad(P, 1, mode="reflect")
    return (
        Ppad[2:,  1:-1] +   # 右邻
        Ppad[:-2, 1:-1] +   # 左邻
        Ppad[1:-1, 2:]  +   # 上邻
        Ppad[1:-1, :-2]     # 下邻
    )

def A_h_c(phi, h):
    return (4 * phi - neighbors_sum_c(phi)) / (h * h)

def A_h_a(phi, h):
    return (4 * phi - neighbors_sum_a(phi)) / (h * h)

def dot(A, B):
    return float(np.sum(A * B))

def dot_w(A, B, W):
    return float(np.sum(A * B * W))

def dot_w_matmul(A, B, W):
    return float((A * W).ravel() @ B.ravel())

def cg_solve(f, h, tol=1e-8, max_iter=200000, variant="c", observer=None):
    if variant not in ("a", "b", "c", "d"):
        raise ValueError(f"未知的写法: {variant!r}，可选 'a'、'b'、'c'、'd'")
    apply_A = A_h_a if variant in ("a", "b") else A_h_c
    weighted_dot = dot_w if variant in ("a", "c") else dot_w_matmul
    N = f.shape[0] - 1
    w = np.ones_like(f)
    w[0, :] *= 0.5
    w[-1, :] *= 0.5
    w[:, 0] *= 0.5
    w[:, -1] *= 0.5    # 角点被乘两次，自然变成 0.25
    f = f - np.sum(w * f) / np.sum(w)
    x = np.zeros_like(f)
    r = f.copy()
    p = r.copy()
    rs_old = weighted_dot(r, r, w)
    K = max_iter
    for k in range(max_iter + 1):
        res = float(np.max(np.abs(r)))
        if observer is not None:
            observer(k, r)    # 只读记录当前的 r_k
        if res < tol:
            K = k
            break
        if k == max_iter:
            K = max_iter
            break

        q = apply_A(p, h)
        alpha = rs_old / weighted_dot(p, q, w)

        x = x + alpha * p
        r = r - alpha * q
        rs_new = weighted_dot(r, r, w)

        beta = rs_new / rs_old
        p = r + beta * p
        rs_old = rs_new

    return x, K, res

''' # 预条件CG
def cg_solve(f, h, tol=1e-8, max_iter=200000):
    N = f.shape[0] - 1
    W = np.ones_like(f)
    W[0, :] *= 0.5; W[-1, :] *= 0.5
    W[:, 0] *= 0.5; W[:, -1] *= 0.5   # 角点自动变 1/4

    # f 去零空间：常数向量在 W-内积下的分量
    f = f - np.sum(W * f) / np.sum(W)

    def dot(u, v):
        return float(np.sum(u * v))

    x = np.zeros_like(f)
    r = f.copy()
    z = W * r          # 预条件残差
    p = z.copy()
    rz_old = dot(r, z)

    K = max_iter
    for k in range(max_iter + 1):
        res = float(np.max(np.abs(r)))
        if res < tol:
            K = k
            break
        if k == max_iter:
            K = max_iter
            break

        q = A_h_c(p, h)
        alpha = rz_old / dot(p, q)

        x = x + alpha * p
        r = r - alpha * q
        z = W * r
        rz_new = dot(r, z)

        beta = rz_new / rz_old
        p = z + beta * p
        rz_old = rz_new

    return x, K, res
'''
# 原来的普通内积 a/c 对照版本，供 trace_chain.py 使用。
def cg_solve_unweighted(f, h, tol=1e-8, max_iter=200000, observer=None):
    xa = np.zeros_like(f, dtype=np.float64)
    xc = np.zeros_like(f, dtype=np.float64)
    ra = f.copy()
    rc = f.copy()
    pa = ra.copy()
    pc = rc.copy()
    rs_old_a = dot(ra, ra)
    rs_old_c = dot(rc, rc)
    record = []


    K_a = None
    K_c = None
    for k in range(max_iter+ 1):
        resa = float(np.max(np.abs(ra)))
        resc = float(np.max(np.abs(rc)))
        record.append((k, resa, resc))
        if K_a is None and resa < tol:
            K_a = k
        if K_c is None and resc < tol:
            K_c = k
        if K_a is not None and K_c is not None:
            break
        if k == max_iter:
            if K_a is None:
                K_a = k
            if K_c is None:
                K_c = k
            break
        observe_step = observer is not None and K_a is None and K_c is None
        if observe_step:
            numerator_a, numerator_c = rs_old_a, rs_old_c
        if K_a is None:
            qa = A_h_a(pa, h)
            denominator_a = dot(pa, qa)
            alphaa = rs_old_a / denominator_a
            xa = xa + alphaa * pa
            ra = ra - alphaa * qa
            rs_new_a = dot(ra, ra)
            beta_a = dot(ra, ra) / rs_old_a
            pa = ra + beta_a * pa
            rs_old_a = rs_new_a

        if K_c is None:
            qc = A_h_c(pc, h)
            denominator_c = dot(pc, qc)
            alphac = rs_old_c / denominator_c
            xc = xc + alphac * pc
            rc = rc - alphac * qc
            rs_new_c = dot(rc, rc)
            beta_c = dot(rc, rc) / rs_old_c
            pc = rc + beta_c * pc
            rs_old_c = rs_new_c

        if observe_step:
            observer(k, qa, qc, numerator_a, numerator_c, denominator_a, denominator_c,
                     alphaa, alphac, ra, rc)

    return xa, xc, K_a, K_c, record
def run_case(N):
    h = 1.0 / N
    f = build_F(N, h)
    return cg_solve(f, h)


def save_comparison(N, record, K_a, K_c):
    # 只保存两路都仍有实际迭代数据的共同轮次。
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    path = Path(__file__).resolve().parent / f"comparison_N{N}_{timestamp}.csv"
    with path.open("x", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["k", "residual_a", "residual_c", "absolute_difference", "relative_difference"])
        for k, resa, resc in record:
            if k > min(K_a, K_c):
                break
            difference = abs(resa - resc)
            scale = max(abs(resa), abs(resc))
            relative = difference / scale if scale else 0.0
            writer.writerow([k, resa, resc, difference, relative])
    return path


if __name__ == "__main__":
    N = 128
    x, K, res = run_case(N)
    status = "收敛" if res < 1e-8 else "达到上限，未收敛"
    print(f"加权内积 CG（写法 c）: N={N}, {status}, k={K}, residual={res:.10e}")

