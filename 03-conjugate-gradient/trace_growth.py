# 2026-11-03 Claude：记录写法 a、c 两路残差之差随步数的变化，比较不加权和加权两种 CG，并作图。
# 只读取用户写的 cg_solve_unweighted / cg_solve 每步的 r，不改变 CG 更新。
import argparse
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

from conjugate_gradient import build_F, cg_solve, cg_solve_unweighted


def unweighted_curve(f, h):
    """返回 (步数, max|r_a - r_c|, max|r_c|)，步数从 1 开始。"""
    rows = []

    def record(k, qa, qc, na, nc, da, dc, aa, ac, ra, rc):
        rows.append((k + 1, float(np.max(np.abs(ra - rc))), float(np.max(np.abs(rc)))))

    _, _, ka, kc, _ = cg_solve_unweighted(f, h, observer=record)
    return np.array(rows), ka, kc


def weighted_curve(f, h):
    history = {}
    ks = {}
    for variant in ("a", "c"):
        steps = {}
        _, ks[variant], _ = cg_solve(f, h, variant=variant,
                                     observer=lambda k, r, s=steps: s.__setitem__(k, r.copy()))
        history[variant] = steps
    common = sorted(set(history["a"]) & set(history["c"]))
    rows = [(k, float(np.max(np.abs(history["a"][k] - history["c"][k]))),
             float(np.max(np.abs(history["c"][k])))) for k in common if k > 0]
    return np.array(rows), ks["a"], ks["c"]


def growth_per_step(steps, relative, low=1e-14, high=1e-3):
    """在相对差落在 [low, high] 的那段上拟合 log10，返回每步的平均放大倍数和所用区间。"""
    mask = (relative >= low) & (relative <= high)
    if np.count_nonzero(mask) < 3:
        return None
    slope = np.polyfit(steps[mask], np.log10(relative[mask]), 1)[0]
    return 10 ** slope, int(steps[mask][0]), int(steps[mask][-1])


def main():
    parser = argparse.ArgumentParser(description="比较不加权/加权 CG 中 a、c 两路的差别如何随步数变化")
    parser.add_argument("--n", type=int, default=64)
    args = parser.parse_args()
    n = args.n
    h = 1.0 / n
    f = build_F(n, None)

    un, ka_u, kc_u = unweighted_curve(f, h)
    wt, ka_w, kc_w = weighted_curve(f, h)
    print(f"N={n}")
    print(f"不加权：a 停在 {ka_u} 步，c 停在 {kc_u} 步；记录到第 {int(un[-1, 0])} 步")
    print(f"加权：  a 停在 {ka_w} 步，c 停在 {kc_w} 步；记录到第 {int(wt[-1, 0])} 步")

    curves = {"不加权": un, "加权": wt}
    print("\n相对差 = max|r_a - r_c| / max|r_c|")
    print(f"{'步数':>6} | {'不加权 相对差':>14} {'不加权 max|r_c|':>16} | {'加权 相对差':>12} {'加权 max|r_c|':>14}")
    for k in (1, 2, 5, 10, 15, 20, 25, 30, 40, 50, 60, 70, 80, 89, 100, 200, 1000, 5000, 25141):
        cells = []
        for name in ("不加权", "加权"):
            data = curves[name]
            hit = data[data[:, 0] == k]
            if hit.size:
                cells.append(f"{hit[0, 1] / hit[0, 2]:.3e}")
                cells.append(f"{hit[0, 2]:.3e}")
            else:
                cells += ["—", "—"]
        print(f"{k:>6} | {cells[0]:>14} {cells[1]:>16} | {cells[2]:>12} {cells[3]:>14}")

    print()
    for name, data in curves.items():
        g = growth_per_step(data[:, 0], data[:, 1] / data[:, 2])
        if g:
            print(f"{name}：相对差在 1e-14 到 1e-3 之间的那段（第 {g[1]}–{g[2]} 步），平均每步放大 {g[0]:.2f} 倍")
        else:
            print(f"{name}：相对差落在 1e-14 到 1e-3 之间的点不足 3 个，没有拟合")

    fonts = {font.name for font in font_manager.fontManager.ttflist}
    zh = next((x for x in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC") if x in fonts), None)
    if zh:
        plt.rcParams["font.sans-serif"] = [zh]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), constrained_layout=True)
    colors = {"不加权": "#c0392b", "加权": "#1261a0"}
    for name, data in curves.items():
        axes[0].semilogy(data[:, 0], data[:, 1] / data[:, 2], color=colors[name], lw=1.2,
                         label=name if zh else ("unweighted" if name == "不加权" else "weighted"))
    axes[0].set_xlim(0, 120)
    axes[0].set_title("前 120 步" if zh else "first 120 steps")
    axes[0].legend(frameon=False)
    axes[1].loglog(un[:, 0], un[:, 1] / un[:, 2], color=colors["不加权"], lw=0.8)
    axes[1].set_title("不加权，全程" if zh else "unweighted, full run")
    for ax in axes:
        ax.set_xlabel("步数 k" if zh else "step k")
        ax.set_ylabel(r"$\max|r_a-r_c|\,/\,\max|r_c|$")
        ax.grid(True, color="#dddddd", lw=0.7)
    fig.suptitle(f"写法 a、c 两路残差的相对差（N={n}）" if zh else f"relative a-c difference (N={n})")
    out = Path(__file__).resolve().parent / f"growth_N{n}_{datetime.now():%Y%m%d_%H%M%S}.png"
    fig.savefig(out, dpi=150)
    print(f"\n图：{out}")


if __name__ == "__main__":
    main()
