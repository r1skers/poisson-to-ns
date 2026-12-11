# 2026-11-02 Codex：绘制已有 a/c 残差对照数据，不参与 CG 迭代。
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np


def read_comparison(path):
    with path.open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        columns = ["k", "residual_a", "residual_c", "absolute_difference", "relative_difference"]
        missing = set(columns) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"缺少列：{', '.join(sorted(missing))}")
        rows = [[float(row[name]) for name in columns] for row in reader]
    if not rows:
        raise ValueError("CSV 没有数据行")
    return np.asarray(rows, dtype=np.float64)


def plot_comparison(source, destination):
    data = read_comparison(source)
    k, residual_a, residual_c, absolute, relative = data.T
    if destination.exists():
        raise FileExistsError(f"输出文件已存在：{destination}")

    available_fonts = {font.name for font in font_manager.fontManager.ttflist}
    chinese_font = next((font for font in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC")
                         if font in available_fonts), None)
    if chinese_font:
        plt.rcParams["font.sans-serif"] = [chinese_font]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    fig, axes = plt.subplots(3, 1, figsize=(11, 10), sharex=True, constrained_layout=True)
    fig.suptitle("CG：两种加法顺序的残差对照" if chinese_font else "CG residual comparison", fontsize=16)
    axes[0].plot(k, residual_a, color="#1261a0", linewidth=1.2, label="a")
    axes[0].plot(k, residual_c, color="#e26b38", linewidth=1.2, alpha=0.85, label="c")
    axes[0].axhline(1e-8, color="#858585", linewidth=0.9, linestyle="--", label="tol = 1e-8")
    axes[0].set_ylabel("max |r|（递推残差）" if chinese_font else "max |r| (recursive)")
    axes[0].legend(loc="best", frameon=False, ncol=3)

    for ax, values, color, zh_label, en_label in (
        (axes[1], absolute, "#7651a8", "绝对差 |a - c|", "absolute difference"),
        (axes[2], relative, "#16826b", "相对差 |a - c| / max(|a|, |c|)", "relative difference"),
    ):
        ax.plot(k, np.where(values > 0, values, np.nan), color=color, linewidth=1.0)
        ax.set_ylabel(zh_label if chinese_font else en_label)
        zeros = int(np.count_nonzero(values == 0))
        if zeros:
            note = f"{zeros} 个零值未显示在对数纵轴" if chinese_font else f"{zeros} zero values omitted on log axis"
            ax.text(0.01, 0.95, note, transform=ax.transAxes, fontsize=8, color="#666666", va="top")

    for ax in axes:
        ax.set_yscale("log")
        ax.grid(True, which="major", color="#dddddd", linewidth=0.7)
        ax.set_axisbelow(True)
    axes[-1].set_xscale("symlog", linthresh=10)
    axes[-1].set_xlim(0, max(float(k[-1]), 10.0))
    axes[-1].set_xlabel("迭代轮数 k（0–10 为线性，其后为对数）" if chinese_font
                        else "iteration k (linear to 10, logarithmic after)")
    fig.text(0.99, 0.002, "只显示两路的共同轮次；差值为两条 max|r| 曲线之差" if chinese_font
             else "Common iterations only; differences compare the two max|r| curves",
             ha="right", va="bottom", fontsize=8, color="#666666")
    fig.savefig(destination, dpi=180, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="绘制 comparison CSV 中的残差和差值")
    parser.add_argument("csv_path", type=Path, help="输入的 comparison CSV 路径")
    parser.add_argument("--output", type=Path, help="输出图片路径；默认与 CSV 同目录")
    args = parser.parse_args()
    output = args.output or args.csv_path.with_name(args.csv_path.stem + "_plot.png")
    plot_comparison(args.csv_path, output)
    print(f"图片已保存：{output.resolve()}")
