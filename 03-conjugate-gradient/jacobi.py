# 2026-10-28 Claude 改动（胶水代码，按用户的选择）：
#   1. 读 data.csv 的那段从模块顶层挪进 __main__，路径改为相对本文件所在目录；
#   2. build_F 和 solve_case 加了 case 参数（"A" / "B" / "B_fixed"），三个源项公式原样搬进分支。
# 以上两处改动没有动迭代、残差、边界处理、误差计算。
# 之后用户自己把 max_abs_residual 改成了向量化（2026-10-28，核对记录见 README 日志）。
import numpy as np
import csv
from pathlib import Path

DATA_CSV = Path(__file__).resolve().parent / "data.csv"

PI = np.pi

def build_F(N, case):
    h = 1.0 / N
    idx = np.arange(N + 1)
    X, Y = np.meshgrid(idx * h, idx * h, indexing="ij")
    if case == "A":
        return 2 * PI**2 * np.cos(PI * X) * np.cos(PI * Y)
    if case == "B":
        return X**2 + Y**2 - 2/3
    if case == "B_fixed":      # 修正后的 B：源项减去 h**2/3
        return X**2 + Y**2 - 2/3 - h**2 /3
    raise ValueError(f"未知的 case: {case!r}，可选 'A'、'B'、'B_fixed'")


def neighbors_sum(P):
    Ppad = np.pad(P, 1, mode="reflect")
    return (
        Ppad[:-2, 1:-1] +   # 左邻
        Ppad[2:,  1:-1] +   # 右邻
        Ppad[1:-1, :-2] +   # 下邻
        Ppad[1:-1, 2:]      # 上邻
    )

def jacobi_step(P, F, h):
    S = neighbors_sum(P)
    return 0.25 * (S + h**2 * F)

def max_abs_residual(P, F, h):
    h2 = h*h
    m = 0.0
    res = abs((4 * P - neighbors_sum(P) - h2 * F)/h2)
    m = np.max(res)
    return m

def solve_case(N, case, tol=1e-8, max_iter=200000):
    h = 1.0 / N
    P = np.zeros((N+1, N+1), dtype=np.float64)
    F = build_F(N, case)
    k = 0
    while True:
        res = max_abs_residual(P, F, h)
        if res < tol:
            K = k
            break
        if k >= max_iter:
            K = k
            break
        P = jacobi_step(P, F, h)
        k += 1
    return P, K, res, float(np.mean(P))


if __name__ == "__main__":
    with open(DATA_CSV, encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)

        for row in reader:
            case = row["case"]                         # 字符串，例如 "A"
            n = int(row["N"])                          # 整数
            k = int(row["k"])
            residual = float(row["max_abs_residual"])   # 浮点数
            mean_p = float(row["mean_p"])

            if case == "B" and n == 16 and k == 200000:
                print(case, n, k, residual, mean_p)

    for N in [16, 32, 64, 128]:
        P, K, res, mean_p = solve_case(N, "B_fixed")

        # 计算每个节点的坐标和 B 的精确解
        x = np.arange(N + 1) / N
        X, Y = np.meshgrid(x, x, indexing="ij")
        exact = (X**2 + Y**2) / 6 - (X**4 + Y**4) / 12

        # 分别减去均值，消除常数差异
        P_centered = P - np.mean(P)
        exact_centered = exact - np.mean(exact)

        max_error = np.max(np.abs(P_centered - exact_centered))

        print(f"N={N}, k={K}, residual={res:.6e}, max_error={max_error:.6e}")