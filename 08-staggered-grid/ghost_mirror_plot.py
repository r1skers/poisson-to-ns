"""Neumann 镜像 ghost：节点型 vs 格心型网格，光滑余弦 vs 棋盘格。

横轴单位是格距 h（s = x / h），墙在 s = 0。
实心点：网格上的值；空心圈：pad 补出来的 ghost；虚线：曲线在墙外的真实延拓。
ghost 落在虚线上 → 镜像与曲线一致；不在虚线上 → 墙边会把这个模态削掉。
"""
import numpy as np
import matplotlib.pyplot as plt

H_PER_HALF_WAVE = 4  # 光滑余弦 cos(pi x) 取 h = 1/4，即半个波长 4 格

def smooth(s):
    return np.cos(np.pi * s / H_PER_HALF_WAVE)

def nyquist_cos(s):          # 节点上的棋盘格：关于墙为偶
    return np.cos(np.pi * s)

def nyquist_sin(s):          # 格心上的棋盘格：关于墙为奇
    return np.sin(np.pi * s)

NODES = np.arange(0, 5)              # 节点型：s = 0, 1, 2, ...（第一个点在墙上）
CENTERS = np.arange(0, 4) + 0.5      # 格心型：s = 0.5, 1.5, ...（第一个点离墙半格）

def ghost(samples, values, mode):
    """返回墙外 ghost 的位置和 pad 给出的值。"""
    if mode == "reflect":            # 镜面在第一个点上：ghost = 第二个点
        return samples[0] - (samples[1] - samples[0]), values[1]
    if mode == "symmetric":          # 镜面在数组边缘：ghost = 第一个点自己
        return samples[0] - (samples[1] - samples[0]), values[0]
    raise ValueError(mode)

CASES = [
    # (标题, 曲线, 采样点, pad 模式)
    ("Node grid (02): smooth cosine",      smooth,      NODES,   "reflect"),
    ("Node grid (02): checkerboard",       nyquist_cos, NODES,   "reflect"),
    ("Cell-centered (08 B): smooth cosine", smooth,     CENTERS, "symmetric"),
    ("Cell-centered (08 B): checkerboard", nyquist_sin, CENTERS, "symmetric"),
]

def draw(ax, title, f, samples, mode):
    s_line = np.linspace(-1.5, 4.2, 400)
    vals = f(samples)
    gs, gv = ghost(samples, vals, mode)
    true_gv = f(gs)
    ok = np.isclose(gv, true_gv)

    ax.axhline(0, color="0.85", lw=0.8, zorder=0)
    ax.axvline(0, color="0.3", lw=2.5)
    ax.text(0.08, 1.32, "wall", fontsize=9, color="0.3")
    ax.plot(s_line, f(s_line), "--", color="0.55", lw=1)
    ax.plot(samples, vals, "o", ms=7, color="#1D9E75", mec="#0F6E56")

    color = "#1D9E75" if ok else "#D85A30"
    ax.plot(gs, gv, "o", ms=10, mfc="none", mec=color, mew=2)
    if not ok:
        ax.annotate("", xy=(gs, true_gv), xytext=(gs, gv),
                    arrowprops=dict(arrowstyle="<->", color=color, ls=":"))

    verdict = "ghost on the curve" if ok else "ghost off the curve: damped at wall"
    ax.set_title(title, fontsize=11)
    ax.set_xlabel(f"s = x / h      ({verdict})", fontsize=9)
    ax.set_xlim(-1.6, 4.3)
    ax.set_ylim(-1.45, 1.5)
    ax.set_yticks([-1, 0, 1])
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)

def main():
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5), constrained_layout=True)
    for ax, case in zip(axes.flat, CASES):
        draw(ax, *case)
    fig.suptitle("Neumann mirror ghost: filled = grid values, hollow = padded ghost, "
                 "dashed = true continuation", fontsize=11)
    fig.savefig("ghost_mirror.png", dpi=150)
    plt.show()

if __name__ == "__main__":
    main()
