# 2026-10-31 Codex：运行入口和参考数据对照；投影算法由用户编写。
import argparse
import csv
import math
from pathlib import Path

from jacobi import solve_projection


def read_reference(n):
    path = Path(__file__).resolve().parent / "data.csv"
    with path.open(encoding="utf-8", newline="") as file:
        return [
            (int(row["k"]), float(row["max_abs_residual"]), float(row["max_abs_div"]))
            for row in csv.DictReader(file)
            if int(row["N"]) == n
        ]


def main():
    parser = argparse.ArgumentParser(description="运行投影并对照题目的参考数据")
    parser.add_argument("--n", type=int, nargs="+", default=[16], choices=[16, 32, 64, 128])
    parser.add_argument("--max-iter", type=int, default=200000)
    args = parser.parse_args()
    if args.max_iter < 0:
        parser.error("--max-iter 必须大于或等于 0")

    failed = False
    for n in args.n:
        reference = read_reference(n)
        print(f"正在计算 N={n} ...", flush=True)
        result = solve_projection(n, max_iter=args.max_iter)
        records = {k: (res, div) for k, res, div in result["records"]}
        print(f"N={n}, k={result['K']}, residual={result['residual']:.10e}, "
              f"max_div={result['divergence_max']:.10e}")

        mismatches = []
        checked = 0
        for k, ref_res, ref_div in reference:
            if k not in records:
                continue
            checked += 1
            res, div = records[k]
            if not (math.isclose(res, ref_res, rel_tol=1e-6, abs_tol=1e-10)
                    and math.isclose(div, ref_div, rel_tol=1e-6, abs_tol=1e-10)):
                mismatches.append(k)

        target_k = reference[-1][0]
        reached_limit = result["K"] == args.max_iter and result["residual"] >= 1e-8
        print(f"对照 {checked} 条共同轮次：{len(mismatches)} 条不一致。")
        if reached_limit:
            print(f"本次在上限 {args.max_iter} 轮停止，参考停止轮数为 {target_k}。")
            if args.max_iter >= 200000:
                failed = True
        else:
            print(f"参考停止轮数={target_k}，实际与参考相差 {result['K'] - target_k:+d} 轮。")
        if target_k in records:
            print(f"参考停止轮次的残差：实际={records[target_k][0]:.10e}，"
                  f"参考={reference[-1][1]:.10e}。")
        if mismatches:
            failed = True
            print(f"不一致的前几个轮次：{mismatches[:5]}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
