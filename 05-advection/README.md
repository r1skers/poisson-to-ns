# 课题 5：对流

课题 4 看了 $u^*$ 里的粘性项，剩下的是对流项 $(u\cdot\nabla)u$：流体把东西（包括它自己的速度）带着走。先看最简单的情形：一维、速度恒定 $c = 1$、首尾相接的一个环，环长 1。一个脉冲被带着走：

$$\frac{\partial u}{\partial t} + c\,\frac{\partial u}{\partial x} = 0 .$$

真解是 $u(x,t) = u_0(x - ct)$，形状不变地平移；$t = 1$ 时正好走一圈，回到原处。

## 对流是什么

可以想成一条无损、只有正向波的传输线：脉冲以固定速度往前走，形状不变。环就是把这条线首尾接起来。

离散时，时间上和课题 4 一样用显式 Euler。空间导数要选一侧的差分：信号从左边（上游）来，$j$ 点接下来怎么变，由它和上游的邻点决定，所以取 $(u_j - u_{j-1})/h$。合起来是

$$u_j^{n+1} = u_j^n - \nu\,\big(u_j^n - u_{j-1}^n\big),\qquad \nu = \frac{c\,\Delta t}{h}.$$

$\nu$ 是一步里信号走过的格数。这叫一阶迎风格式。

## 设定

- **环**：$N$ 个节点 $x_j = jh$，$j = 0, \dots, N-1$，$h = 1/N$，首尾相接（$u_{-1}$ 就是 $u_{N-1}$）。$c = 1$。
- **初值**：$u_0(x) = \exp\!\big(-(x-0.5)^2/(2\sigma^2)\big)$，$\sigma = 0.05$。
- **推进**：上面的迎风格式，$\Delta t = \nu h$，走一圈要 $M = N/\nu$ 步（表里的 $\nu$ 都让 $M$ 是整数）。全程 FP64。照下面的写法，表里的数字应该逐位对上：

  ```python
  h = 1.0 / N
  x = np.arange(N) * h
  u = np.exp(-(x - 0.5) ** 2 / (2 * 0.05 ** 2))
  M = round(N / nu)                        # 走一圈的步数
  for n in range(M):
      u = u - nu * (u - np.roll(u, 1))     # np.roll(u, 1)[j] 就是 u[j-1]
  ```
- **记录**：走一圈后的峰高 $\max_j u_j$。真解走一圈后就是初值，峰高是 1。

## 现象

- **$\nu = 1$**：走一圈后和初值几乎一样，逐点的最大差不超过 $1.4\times10^{-20}$。
- **$\nu < 1$**：脉冲变矮、变宽（见 `phenomenon.png` 左图）。$\nu$ 越小，也就是 $\Delta t$ 越小、步数越多，走一圈后反而越矮。同一个 $\nu$ 下，$N$ 越大越接近 1。
- **走一圈后的峰高**：

  | $\nu$ | $N=64$ | $N=128$ | $N=256$ | $N=512$ |
  |---|---|---|---|---|
  | 1 | 1.000000 | 1.000000 | 1.000000 | 1.000000 |
  | 0.8 | 0.666073 | 0.784356 | 0.872859 | 0.929980 |
  | 0.5 | 0.491813 | 0.624468 | 0.749198 | 0.847982 |
  | 0.2 | 0.407929 | 0.534393 | 0.666630 | 0.784458 |
  | 0.1 | 0.388243 | 0.512049 | 0.644639 | 0.766262 |

- **$\nu = 1.05$**：$N$ = 128、256、512 时，分别在第 427、428、414 步第一次出现 $\max|u| > 10$。炸开的地方是相邻格点正负交替的锯齿。

## 目标

1. **复现**：照上面的写法写迎风推进（推进的核心由你写）。表里的峰高应逐个对上；$\nu = 1.05$ 的三个步数也应对上。
2. **解释**：
   - $\nu = 1$ 时，为什么走一圈几乎不变？$\nu < 1$ 时，为什么 $\Delta t$ 越小、步数越多，脉冲反而越矮？（课题 4 里是 $\Delta t$ 越小越准。）峰高由什么决定？
   - 用你的解释先预测：$\nu = 0.5$、$N = 1024$ 时，走一圈后的峰高是多少？写下预测再跑。
   - $\nu$ 稍大于 1 时，为什么会炸？
3. **改**（可选）：$N = 128$、$\nu = 0.5$ 不变（真实流动里各处速度不同，没法处处取 $\nu = 1$）。换一种格式，让走一圈后峰高的误差比迎风小一个数量级以上；迎风的误差是 $1 - 0.624468 \approx 0.376$。

中间冒出来的问题，自己一个个记下、解决。建议：每个子问题动手前，先写下你的预测，再运行、对照。

## 文件

- `phenomenon.png`：左图是 $N = 128$ 时走一圈后的脉冲，灰线是初值，$\nu = 1$ 的结果与它重合；右图是走一圈后的峰高随 $N$ 的变化。
- `data.csv`：列为 `N, nu, j, x, u0, u_after_one_revolution`，表里 5 个 $\nu$、4 个 $N$ 的全部节点都在里面。

## 日志

2026-11-06 由 Claude（协调会话）按上面的设定生成：Windows 11，Python 3.13.12，NumPy 2.4.6，matplotlib 3.10.8，FP64。另写了一份只照本 README 文字实现的脚本，6 组 $(N, \nu)$ 的峰高和最大差、$\nu = 1.05$ 的三个步数都逐位相同。生成脚本没有放进来：先按设定自己复现，对上这些数字再往下走。练习结束后，生成脚本会归档到 `generator/`，便于审计。

 2026-11-08 解释 1：平移、加权混合与峰高下降

把 $\nu$ 看成权重，推得 $\nu=1$ 时的平移关系和两步展开式。Codex 在讨论中补充二项权重、均值和方差的整理，并按用户请求润色为下面的英文记录。

When $\nu=1$, the update becomes

$$u_j^{n+1}=u_{j-1}^n.$$

Each step shifts the whole profile one grid spacing to the right. One revolution takes $N$ steps, so the profile returns to its initial position and shape in exact arithmetic. Floating-point arithmetic can leave a small difference.

For $0<\nu<1$, each step combines two copies of the previous profile. The copy that stays in place has weight $1-\nu$, and the copy shifted one grid spacing to the right has weight $\nu$. After two steps,

$$u_j^{n+2}=(1-\nu)^2u_j^n+2\nu(1-\nu)u_{j-1}^n+\nu^2u_{j-2}^n.$$

For example, when $\nu=0.5$, the three weights are $0.25$, $0.5$, and $0.25$. The three copies have peaks at different positions. At any one position, their weighted sum combines values from different parts of the Gaussian, so the pulse becomes wider and its peak becomes lower.

After $M$ steps, the weight of the copy shifted $k$ grid spacings is

$$w_k=\binom{M}{k}(1-\nu)^{M-k}\nu^k,\qquad k=0,\ldots,M.$$

These are binomial weights. Let $L$ count the total displacement in grid spacings along the path. Its weighted mean and variance are

$$\mathbb E[L]=M\nu,\qquad \operatorname{Var}(L)=M\nu(1-\nu).$$

One step contributes either 0 or 1 grid spacing, with weights $1-\nu$ and $\nu$. Its mean is $\nu$ and its variance is $\nu(1-\nu)$. The binomial weights correspond to independent choices over the steps, so the means and variances add.

One revolution takes $M=N/\nu$ steps. Therefore,

$$\mathbb E[L]=N,\qquad \operatorname{Var}(L)=N(1-\nu).$$

The mean describes how far the profile travels. The variance describes how widely the shifted copies are spread around that mean. For fixed $N$, a smaller $\nu$ gives a larger spread after one revolution. This explains the observed broadening and lower peak qualitatively. Both the initial profile and the distribution of shift weights affect the final peak.

上面的方差以格距的平方为单位。

两步图示采用 $N=20$、$h=\sigma=0.05$、$\nu=0.5$，用于看清副本的错位与叠加。

![三份平移副本](two-step-shifted-pulses.png)

![乘权重后相加](two-step-weighted-sum.png)

### 2026-11-08 峰高的定量预测

用户根据讨论中的高斯近似模型，算出 $N=1024$、$\nu=0.5$ 时的峰高预测为 **约 0.9147**，先写下预测再运行对照。以下推理由 Codex 根据讨论整理。

The physical displacement is $hL$. Its variance after one revolution is

$$s^2=h^2\operatorname{Var}(L)=Nh^2(1-\nu)=h(1-\nu).$$

Approximating the shift distribution by a Gaussian gives a broadened pulse with total variance $V=\sigma^2+s^2$. The update preserves the total area under the pulse. A Gaussian with peak $A$ and variance $V$ has area $A\sqrt{2\pi V}$, while the initial pulse has area $\sqrt{2\pi}\sigma$. Therefore,

$$A\approx\frac{\sigma}{\sqrt{\sigma^2+h(1-\nu)}}.$$

This is an approximate peak formula. It uses a Gaussian approximation for the binomial mixture.

Codex 随后从项目根目录用 `python -B -` 执行内联对照，导入 `05-advection/advection.py` 中用户写的函数，调用 `advection_ring(1024, 0.5, 0.05)`。环境为 Windows 11、Python 3.13.12、NumPy 2.4.6。运行 2048 步，返回数组为 FP64，`blowup=None`，实测峰高为 **0.914656139469**。

用户预测 0.9147 与实测的绝对差约为 $4.39\times10^{-5}$。近似公式保留更多位后的值为 0.914659120760，与实测的绝对差约为 $2.98\times10^{-6}$。预测与实测四舍五入到四位小数都为 0.9147。

### 2026-11-08 $\nu>1$ 与留待后续的学习

用户注意到把 $\nu>1$ 代入 $h(1-\nu)$ 会得到负数。讨论中澄清，概率与方差的解释要求权重非负，即 $0\le\nu\le1$，走完一圈还要求 $\nu>0$。$\nu>1$ 时，原递推中的 $1-\nu$ 为负，更新可能越过两个旧值的范围。例如 $\nu=1.05$、本格为 0.8、上游格为 1 时，新值为 1.01。这说明单步可能越界，持续放大的分析留待继续。

用户询问其他 agent 提到的两个概念，并决定先记录，之后再展开学习。

- **特征线（characteristics）** 跟着 $x=x_0+ct$ 追踪真解，沿这条路径 $u$ 保持不变。
- **傅里叶放大因子（Fourier amplification factor）** 追踪某个空间模态每步的倍率。课题 04 中把棋盘格代入递推、求每步倍率，是这一思路的一个特例。后续可从一维相邻正负交替的图案接着学。

### 2026-11-08 当前复现核对与收尾范围

Codex 从项目根目录用 `python -B -` 执行内联脚本，导入用户写的 `advection_ring` 逐组核对。环境为 Windows 11、Python 3.13.12、NumPy 2.4.6。$\nu\le1$ 的 20 组峰高按参考表的六位小数全部一致，输出为 `stable table matched=20/20`。峰高预测对照也已完成，见上一节。

$\nu=1.05$ 的三组停止步数仍需修正运行口径。当前函数对所有 $\nu$ 都只运行 `M=round(N/nu)` 步，`n_max` 尚未用于循环。$N=128,256$ 分别在 122、244 步结束，返回 `blowup=None`，尚未走到参考超限步数 427、428。$N=512$ 返回 413，而循环从 0 计数，对应实际第 414 步超限。

当前收尾待补的是 $\nu>1$ 的超限复现，以及把单步越界接到持续放大的解释。特征线和一般的傅里叶分析按用户决定留作后续学习。目标 3 的新格式属于可选项。

### 2026-11-10 目标 3 完成，引导实现 Lax–Wendroff

用户选择在引导下做可选改法。讨论从显式 Euler 的时间 Taylor 展开多保留一项出发，用对流方程得到 $u_t=-cu_x$、$u_{tt}=c^2u_{xx}$，再用中心空间差分，得到 Lax–Wendroff 更新。

用户整理各项系数，并写出左右邻点和新更新式。$\nu=0.5$ 时，左、本、右的系数分别为 $0.375,0.75,-0.125$，所有项取自旧数组。用户在运行前给出的定性预测是，一圈后的峰高会比原迎风格式更高；预测依据是初始峰顶处新格式单步下降更少。

Codex 核对代码，并在 Windows 11、Python 3.13.12、NumPy 2.4.6 环境下调用用户的 `advection_ring(128, 0.5, 0.05)`，FP64 推进 256 步到 $t=1$。结果如下，峰高误差取 $|1-\max_j u_j|$。

| 方法 | 一圈后峰高 | 峰高误差 |
|---|---:|---:|
| 原迎风，取参考表数值 | 0.624468 | 0.375532 |
| 用户实现的 Lax–Wendroff | 0.982276973644 | 0.017723026356 |

峰高误差缩小约 21.2 倍，满足目标 3 中“小一个数量级以上”的要求。用户随后将主程序固定为 $N=128,\nu=0.5$。Codex 从项目根目录运行 `python -B 05-advection/advection.py`，输出 `peak=9.822770e-01`。

当前代码采用 $\nu=0.5$ 的固定系数。11 月 8 日的参考表核对记录对应修改前的迎风实现。目标 3 这项完成，前面记录的迎风格式 $\nu>1$ 收尾问题继续保留。

### 2026-11-15 协调会话审计

- 目标 3 的 Lax–Wendroff：系数（$\nu=0.5$ 时左、本、右为 $0.375,0.75,-0.125$）和一圈后的峰高 0.982277 与答案一致。
- 仍开着：$\nu=1.05$ 的三个停止步数（要先恢复迎风更新，并让循环一直跑到超限），以及 $\nu>1$ 为什么会持续放大。
- 生成脚本等 05 收尾后再归档。

### 2026-11-17 为什么 $\nu>1$ 时锯齿会持续放大

用户沿用课题 04 的棋盘格思路，在引导下把相邻格点交替取 $+a,-a$ 的扰动代入迎风更新式（Codex 整理）。在偶数节点的周期网格上，本格为 $+a$、左邻为 $-a$ 时，更新结果为

$$a-\nu\big(a-(-a)\big)=(1-2\nu)a.$$

本格为 $-a$ 时结果取反，因此每一步都保留正负交替的图案，整个扰动乘上同一个倍率 $1-2\nu$。用户推出 $\nu=1$ 是临界值，此时倍率为 $-1$，锯齿翻号而振幅不变。$\nu>1$ 时倍率小于 $-1$，振幅每步都增大。

对 $\nu=1.05$，用户算出倍率 $-1.1$。若初始锯齿振幅为 $a_0>0$，经过 $k$ 步就变成 $a_0\,1.1^k$。迎风更新是线性的，脉冲中的这种非零扰动也按此规律增长，最终能使 $\max_j|u_j|$ 超过阈值 10。至此解释了持续放大，三组首次超限步数的复现仍留待核对。用户准备转向课题 07。

### 2026-11-19 验收与归档（Claude，协调会话）

- 与答案对照，下面几项一致：目标 2 的三问（$\nu=1$ 的平移；二项权重、峰高公式和 $N=1024$ 的预测；$\nu>1$ 时锯齿每步乘 $1-2\nu$），以及可选的目标 3。
- 目标 1 里 $\nu=1.05$ 的三个停止步数，还没用用户的代码复现（现在的 `advection.py` 是 Lax–Wendroff）。这一步只是运行核对，不涉及答案；参考数字见上面的"现象"一节。
- 生成脚本已归档到 `generator/`，包括 `gen_and_plot.py`、`answer_key.txt`（2026-11-19 重跑的输出）和 `indep_check.py`。重跑得到的 `data.csv`、`phenomenon.png` 与本目录的逐字节相同（Windows 11，Python 3.13.12，NumPy 2.4.6，matplotlib 3.10.8）。
- 归档版的答案部分只保留用户已经得出的结论。
