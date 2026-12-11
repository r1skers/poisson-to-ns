# 2026-11-02 Codex：单步对照工具；调用用户写的源项、算子和内积。
import argparse

import numpy as np

from conjugate_gradient import A_h_a, A_h_c, build_F, dot


def compare_one_step(N):
    h = 1.0 / N
    f = build_F(N, None)

    # 比较第 0 步：两路共用同一份初始状态。
    r = f.copy()
    p = r.copy()
    rs_old = dot(r, r)

    q_a = A_h_a(p, h)
    q_c = A_h_c(p, h)
    alpha_a = rs_old / dot(p, q_a)
    alpha_c = rs_old / dot(p, q_c)
    r_next_a = r - alpha_a * q_a
    r_next_c = r - alpha_c * q_c

    print(f"N={N}, 从同一份第 0 轮状态计算第 1 步")
    print(f"q：完全相同={np.array_equal(q_a, q_c)}，"
          f"不同节点={np.count_nonzero(q_a != q_c)}，"
          f"最大绝对差={np.max(np.abs(q_a - q_c)):.12e}")
    print(f"alpha：a={alpha_a:.17e}，c={alpha_c:.17e}，"
          f"绝对差={abs(alpha_a - alpha_c):.12e}")
    print(f"下一轮 r：完全相同={np.array_equal(r_next_a, r_next_c)}，"
          f"不同节点={np.count_nonzero(r_next_a != r_next_c)}，"
          f"最大绝对差={np.max(np.abs(r_next_a - r_next_c)):.12e}")
    print(f"下一轮 max|r|：a={np.max(np.abs(r_next_a)):.12e}，"
          f"c={np.max(np.abs(r_next_c)):.12e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="比较相同初始状态下 CG 的第一步")
    parser.add_argument("--n", type=int, default=64, help="网格等分数，默认 64")
    args = parser.parse_args()
    if args.n < 2:
        parser.error("N 必须至少为 2")
    compare_one_step(args.n)
