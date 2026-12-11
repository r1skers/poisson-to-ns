# poisson-to-ns

从 Poisson 走到不可压 NS 的路上，一个个从现象切入的小课题。每个课题给出设定和现象（图和原始数据），原因要自己去找。

## 课题

| 编号 | 课题 | 对应 NS 的哪一部分 |
|---|---|---|
| 01 | [封闭方盒里的压力方程](01-closed-box-pressure/README.md) | 投影法第 2 步：压力 Poisson |
| 02 | [投影这一步](02-projection/README.md) | 投影法第 2、3 步：解压力 Poisson，再用梯度修正速度 |
| 03 | [换成 CG](03-conjugate-gradient/README.md) | 压力 Poisson 的解法：从 Jacobi 换成 Krylov 方法 |
| 04 | [时间推进](04-time-stepping/README.md) | 投影法第 1 步：$u^*$ 里粘性项的时间推进 |
| 05 | [对流](05-advection/README.md) | 投影法第 1 步：$u^*$ 里的对流项，先在一维环上看 |
| 06 | [边界层](06-boundary-layer/README.md) | 动量方程里对流和粘性的平衡：一维定常边界层 |
| 07 | [激波](07-burgers-shock/README.md) | 速度带着自己走：一维 Burgers 方程里的间断 |
| 08 | [交错网格](08-staggered-grid/README.md) | 投影法第 2、3 步换到交错网格上：NS 常用的变量摆法 |
| 09 | [方波](09-square-pulse/README.md) | 对流项的格式：二阶格式在陡的地方怎么表现 |
| 10 | [压力解到多准](10-solve-budget/README.md) | 投影法第 2 步：压力方程该解到多准、用什么精度 |

## 建议的做法

- 先按设定复现，对上给出的数字再往下走（允许合理的浮点差异）。
- 每个子问题动手前先写预测，再运行、对照。
- 课题里的数据由 Claude 生成；生成脚本在练习结束后归档到该课题的 `generator/`。
