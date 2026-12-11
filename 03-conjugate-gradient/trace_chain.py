# 2026-11-02 Codex：记录并绘制两路普通内积 CG 的 q、内积、alpha 和下一轮残差。
import argparse
import csv
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

from conjugate_gradient import build_F, cg_solve_unweighted


COLUMNS = (
    "k", "q_max_a", "q_max_c", "q_max_difference",
    "numerator_a", "numerator_c", "numerator_abs_difference",
    "denominator_a", "denominator_c", "denominator_abs_difference",
    "alpha_a", "alpha_c", "alpha_abs_difference",
    "r_next_max_a", "r_next_max_c", "r_next_max_difference",
)


def save_trace(path, rows):
    with path.open("x", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(COLUMNS)
        writer.writerows(rows)


def plot_trace(path, rows, n):
    values = np.asarray(rows, dtype=np.float64)
    k, qa, qc, dq, na, nc, dn, pa, pc, dp, aa, ac, da, ra, rc, dr = values.T

    available_fonts = {font.name for font in font_manager.fontManager.ttflist}
    chinese_font = next((font for font in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC")
                         if font in available_fonts), None)
    if chinese_font:
        plt.rcParams["font.sans-serif"] = [chinese_font]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})

    fig, axes = plt.subplots(5, 2, figsize=(14, 15), sharex=True, constrained_layout=True)
    title = f"普通内积 CG 两条轨迹：q → 内积 → alpha → 残差（N={n}）" if chinese_font else f"Unweighted CG trace (N={n})"
    fig.suptitle(title, fontsize=16)
    axes[0, 0].set_title("两路各自的数值" if chinese_font else "Values in each run")
    axes[0, 1].set_title("两路之间的绝对差值" if chinese_font else "Absolute differences")

    labels = (
        (qa, qc, dq, r"$\max |q_k|$", r"$\max |q_a - q_c|$", False),
        (na, nc, dn, r"分子 $\langle r_k,r_k\rangle$" if chinese_font else r"numerator $\langle r_k,r_k\rangle$", r"$|\mathrm{num}_a - \mathrm{num}_c|$", False),
        (pa, pc, dp, r"分母 $\langle p_k,q_k\rangle$" if chinese_font else r"denominator $\langle p_k,q_k\rangle$", r"$|\mathrm{den}_a - \mathrm{den}_c|$", True),
        (aa, ac, da, r"$\alpha_k$（带符号）" if chinese_font else "alpha (signed)", r"$|\alpha_a - \alpha_c|$", True),
        (ra, rc, dr, r"$\max |r_{k+1}|$", r"$\max |r_a - r_c|$ at $k+1$", False),
    )
    for i, (a, c, difference, value_label, difference_label, signed) in enumerate(labels):
        left, right = axes[i]
        left.plot(k, a, color="#1261a0", linewidth=0.9, label="a")
        left.plot(k, c, color="#e26b38", linewidth=0.9, alpha=0.85, label="c")
        left.set_ylabel(value_label)
        left.legend(loc="best", frameon=False, ncol=2)
        if signed and (np.any(a <= 0) or np.any(c <= 0)):
            # 有非正值时保留符号；线性段不掩盖已记录的非零数值。
            magnitude = np.abs(np.concatenate((a, c)))
            nonzero = magnitude[magnitude > 0]
            threshold = max(float(np.min(nonzero)) / 10, np.finfo(float).tiny) if nonzero.size else 1e-12
            left.set_yscale("symlog", linthresh=threshold)
            left.axhline(0, color="#aaaaaa", linewidth=0.6)
        else:
            left.set_yscale("log")
        if i == 4:
            left.axhline(1e-8, color="#888888", linestyle="--", linewidth=0.8)

        right.plot(k, np.where(difference > 0, difference, np.nan), color="#7651a8", linewidth=0.9)
        right.set_yscale("log")
        if not np.any(difference > 0):
            right.set_ylim(1e-18, 1)
        right.set_ylabel(difference_label)
        zeros = int(np.count_nonzero(difference == 0))
        if zeros:
            note = f"{zeros} 个零值未显示" if chinese_font else f"{zeros} zeros omitted"
            right.text(0.02, 0.95, note, transform=right.transAxes, va="top", fontsize=8, color="#666666")

    for ax in axes.flat:
        ax.grid(True, which="major", color="#dddddd", linewidth=0.7)
        ax.set_axisbelow(True)
        ax.set_xscale("symlog", linthresh=10)
        ax.set_xlim(0, max(float(k[-1]), 10.0))
    xlabel = "迭代轮数 k（0–10 线性，其后对数）" if chinese_font else "iteration k (linear to 10, then logarithmic)"
    note = ("两路独立运行；第 k 步的 q、内积、alpha 对应更新后的 r(k+1)。差异也包含输入状态的变化。"
            if chinese_font else "Independent runs; q, dot products and alpha at k, residual after the update at k+1.")
    fig.supxlabel(xlabel + "\n" + note, fontsize=9)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="记录并绘制两路普通内积 CG 的 q、内积、alpha 与残差")
    parser.add_argument("--n", type=int, default=64, help="网格等分数，默认 64")
    parser.add_argument("--max-iter", type=int, default=200000)
    args = parser.parse_args()
    if args.n < 2 or args.max_iter < 1:
        parser.error("N 必须至少为 2，max-iter 必须至少为 1")

    rows = []

    def record_step(k, qa, qc, numa, numc, dena, denc, alphaa, alphac, ra, rc):
        # ra、rc 为本步更新后的 r(k+1)；只读取，不改动求解器状态。
        rows.append((k, float(np.max(np.abs(qa))), float(np.max(np.abs(qc))),
                     float(np.max(np.abs(qa - qc))), numa, numc, abs(numa - numc),
                     dena, denc, abs(dena - denc), alphaa, alphac, abs(alphaa - alphac),
                     float(np.max(np.abs(ra))), float(np.max(np.abs(rc))),
                     float(np.max(np.abs(ra - rc)))))

    print(f"正在采集普通内积 CG、N={args.n} 的数据……", flush=True)
    h = 1.0 / args.n
    _, _, ka, kc, _ = cg_solve_unweighted(build_F(args.n, None), h, max_iter=args.max_iter, observer=record_step)
    if not rows:
        raise RuntimeError("两路没有共同的更新步骤，无法绘图")

    root = Path(__file__).resolve().parent
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    stem = f"chain_N{args.n}_{timestamp}"
    csv_path = root / f"{stem}.csv"
    image_path = root / f"{stem}.png"
    save_trace(csv_path, rows)
    plot_trace(image_path, rows, args.n)
    print(f"a 的停止轮数={ka}，c 的停止轮数={kc}；共同更新步骤={len(rows)}")
    print(f"数据：{csv_path}")
    print(f"图：{image_path}")


if __name__ == "__main__":
    main()
