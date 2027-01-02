# 离线强化学习实战

**加州大学伯克利分校 CS 185/285｜深度强化学习、决策与控制｜2026 年春季**

**课程原定截止时间为 2026 年 4 月 19 日 23:59**（原文未注明时区）。

[英文原题](https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/homeworks/hw5.pdf) · [离线强化学习起始代码](https://github.com/datawhalechina/easy-rl/tree/master/docs/offline-rl) · [本地与 Modal 运行说明](https://github.com/datawhalechina/easy-rl/blob/master/docs/offline-rl/README.md) · [第十九章 离线强化学习](https://datawhalechina.github.io/easy-rl/#/chapter23/chapter23)

<a id="s1"></a>

## 1　简介

本次作业要求你实现三种离线强化学习算法，并在连续控制任务上评估它们。前两部分使用高斯策略，分别实现 SAC+BC 和隐式 Q 学习（IQL）。第三部分实现流 Q 学习（FQL），用表达能力更强的流策略表示动作分布。

你将在 OGBench（Park 等，2025a）的模拟机器人环境中训练、调参和评估。状态和动作都是连续的，每个动作分量的有效范围为 $[-1,1]$。

![OGBench 的三项任务，从左到右为机械臂操作方块、蚂蚁机器人踢球和迷宫导航](./img/hw5/tasks.png)

**先看实验要求。** 两个必做任务各选一次表现最好的运行提交。`antmaze-medium` 只用来调试。表中百分比都是严格超过对应数值。

| 实验组 | 实现 | `cube-single` | `antsoccer-arena` | `antmaze-medium`（可选） |
| --- | --- | --- | --- | --- |
| `q1` | [SAC+BC](#s2-2) | 100 万步时 > 75% | 100 万步时 > 5% | 100 万步时 > 80% |
| `q2` | [IQL](#s3-2) | 100 万步时 > 60% | 100 万步时 > 5% | 100 万步时 > 70% |
| `q3` | [FQL](#s4-4) | 100 万步最终值 > 80% | **100 万步内最佳值 > 30%** | 100 万步最终值 > 80% |

一次训练可能需要约 6 小时。多个算法、环境和超参数组合会很快用掉大量算力。请尽早开始，先用调试任务排查实现，再安排正式实验。课程组建议在一张 GPU 上并行训练 4 个智能体。按每个智能体 100 万步计算，原题给出的参考耗时如下。

| 同时训练 4 个智能体 | 单张 NVIDIA T4 | 单张 NVIDIA A10 |
| --- | --- | --- |
| SAC+BC | 4 至 6 小时 | 3 至 5 小时 |
| IQL | 3 至 5 小时 | 2 至 4 小时 |
| FQL | 5 至 7 小时 | 4 至 6 小时 |

### 目录

1. [简介](#s1)
2. [用行为正则化做离线强化学习](#s2) · [算法](#s2-1) · [实现与实验](#s2-2)
3. [隐式 Q 学习](#s3) · [算法](#s3-1) · [实现与实验](#s3-2)
4. [基于流策略的离线强化学习](#s4) · [FBRAC](#s4-1) · [FQL 的思路](#s4-2) · [算法](#s4-3) · [实现与实验](#s4-4)
5. [代码、日志与报告提交要求](#s5)
6. [参考文献](#refs)

**译注。** 以下沿用原题的公式编号。用 $d=|\mathcal A|$ 表示动作向量的维数，用 $\mathcal D$ 表示离线数据集。三个算法都使用符号 $\alpha$，但含义不同。运行示例把原题的随机种子和超参数占位符换成了可直接使用的示例数值。调参时请改成自己的取值，它们不代表最佳配置。

<a id="s2"></a>

## 2　用行为正则化做离线强化学习

一种直接的做法是，在现有离策略强化学习算法的策略损失中加入行为克隆（behavioral cloning，BC）项。DDPG（Lillicrap 等，2016）、TD3（Fujimoto 等，2018）和 SAC（Haarnoja 等，2018a）都可以这样改。BC 项限制学到的策略偏离数据中行为动作分布的程度，从而缓解离线学习中的分布偏移。

TD3+BC（Fujimoto 和 Gu，2021）就是给 TD3 的演员损失加上 BC 项。本题把基础算法换成 SAC，得到 SAC+BC。两种方法在实践中往往表现相近，使用 SAC 还可以复用之前作业里的实现。

<a id="s2-1"></a>

### 2.1　算法

SAC+BC 训练两个动作价值函数 $Q_1,Q_2:\mathcal S\times\mathcal A\to\mathbb R$、一个高斯策略 $\pi:\mathcal S\to\Delta(\mathcal A)$，以及一个可学习的正熵系数 $\beta>0$。其中 $\Delta(\mathcal A)$ 表示动作空间上的概率分布集合。

**Q 函数。** 从数据集抽取转移 $(s,a,r,s')$，再从当前策略抽取下一动作 $a'\sim\pi(\cdot\mid s')$。最小化贝尔曼误差

$$
\mathcal L(Q)=\sum_{i=1}^{2}
\mathbb E_{(s,a,r,s')\sim\mathcal D,\ a'\sim\pi(\cdot\mid s')}
\left[(Q_i(s,a)-y)^2\right].
\tag{1}
$$

$$
y=r+\frac{\gamma}{2}\sum_{j=1}^{2}\bar Q_j(s',a').
\tag{2}
$$

$\bar Q_1,\bar Q_2$ 分别是两个 Q 函数的目标网络。每次梯度更新后，用 Polyak 平均做一次软更新。这里对原始 SAC 的贝尔曼目标做了两处调整。去掉下一状态的熵项，并用两个目标 Q 值的**平均值**替代最小值。这两处改动在离线任务中通常效果更好。

**策略。** $a$ 是数据集记录的动作，$a^\pi$ 是当前策略在同一状态下重新采样的动作。用重参数化技巧训练策略，使下式最小。

$$
\mathcal L(\pi)=\mathbb E_{(s,a)\sim\mathcal D,\ a^\pi\sim\pi(\cdot\mid s)}
\left[
-\frac{1}{2}\sum_{i=1}^2 Q_i(s,a^\pi)
+\frac{\alpha}{d}\|a-a^\pi\|_2^2
+\beta\log\pi(a^\pi\mid s)
\right].
\tag{3}
$$

第一项鼓励高 Q 值动作，第二项把策略动作拉向数据动作，第三项鼓励更高的策略熵。与原始 SAC 演员损失相比，新增的是第二项。行为克隆系数 $\alpha$ 控制这项约束的强度。算法对它通常很敏感，每个任务都要单独调参。

**自动调节熵。** 对熵系数 $\beta$ 做对偶梯度下降，使策略熵接近目标熵 $\bar{\mathcal H}$。相应的损失为

$$
\mathcal L(\beta)=\mathbb E_{s\sim\mathcal D,\ a^\pi\sim\pi(\cdot\mid s)}
\left[\beta\left(-\log\pi(a^\pi\mid s)-\bar{\mathcal H}\right)\right].
\tag{4}
$$

通常设 $\bar{\mathcal H}=-d/2$。自动调节熵的部分已在起始代码中实现，无需重写。想了解这一方法和对偶梯度下降，可以阅读 Haarnoja 等（2018b）的论文第 6 节。

<a id="s2-2"></a>

### 2.2　实现与实验

第一部分要求在 [`src/agents/sacbc_agent.py`](https://github.com/datawhalechina/easy-rl/blob/master/docs/offline-rl/src/agents/sacbc_agent.py) 中补全 `TODO`，然后分别为两个必做任务调整 BC 系数 $\alpha$。开始前建议按下列顺序读代码。

| 文件 | 作用 |
| --- | --- |
| [`src/scripts/run.py`](https://github.com/datawhalechina/easy-rl/blob/master/docs/offline-rl/src/scripts/run.py) | 训练主循环和命令行参数 |
| [`src/networks/rl_networks.py`](https://github.com/datawhalechina/easy-rl/blob/master/docs/offline-rl/src/networks/rl_networks.py) | Q 函数与策略的网络结构 |
| [`src/configs/sacbc_config.py`](https://github.com/datawhalechina/easy-rl/blob/master/docs/offline-rl/src/configs/sacbc_config.py) | 构造网络，生成 SAC+BC 配置 |

这次新增了 `ogbench` 依赖。先进入 [`offline-rl/`](https://github.com/datawhalechina/easy-rl/tree/master/docs/offline-rl) 目录，用 `uv` 安装依赖。以下各组命令都在这个目录中运行。若已在该目录内，直接执行 `uv sync` 即可。

```bash
cd offline-rl
uv sync
```

**必做实验一**　在 `cube-single` 上训练 100 万步，成功率须超过 75%。

```bash
uv run src/scripts/run.py --run_group=q1 --base_config=sacbc \
  --env_name=cube-single-play-singletask-task1-v0 --seed=0 --alpha=30
```

**必做实验二**　在 `antsoccer-arena` 上训练 100 万步，成功率须超过 5%。

```bash
uv run src/scripts/run.py --run_group=q1 --base_config=sacbc \
  --env_name=antsoccer-arena-navigate-singletask-task1-v0 --seed=0 --alpha=3
```

**可选调试**　在 `antmaze-medium` 上训练 100 万步，成功率目标为超过 80%。

```bash
uv run src/scripts/run.py --run_group=q1 --base_config=sacbc \
  --env_name=antmaze-medium-navigate-singletask-task1-v0 --seed=0 --alpha=3
```

**本题交付物**

- SAC+BC 实现，以及两个必做任务上各自最佳运行的日志。
- 报告中给出两项最佳运行的训练曲线，横轴为训练步数，纵轴为成功率。
- 在 `cube-single` 上自选至少 3 个不同的 $\alpha$，给出各自的训练曲线。

**调参建议**

- 在 `cube-single` 上可以从 $\{30,100,300,1000\}$ 开始。在 `antsoccer-arena` 和 `antmaze-medium` 上可以从 $\{1,3,10,30\}$ 开始。最优值可能超出这些范围。
- 式（3）的 BC 项沿动作维度取均值。若改为求和，达到相同约束强度所需的系数会相差一个动作维数 $d$ 的倍数。
- 监控数据动作和策略动作的均方误差（MSE）。增大 $\alpha$ 时，MSE 通常会降低，直到 BC 项主导损失。效果好的配置往往让 MSE 略高于只做行为克隆时能达到的最低值。
- 其他参数采用默认值、实现正确且 $\alpha$ 合适时，`antmaze-medium` 通常在 10 万步时就能超过 80%。`antsoccer-arena` 更难，成功率偏低很常见，但应当高于零。正式提交仍须达到本题的门槛。
- `q_min` 和 `q_max` 是批次内 Q 值的最小值和最大值。每步奖励只能是 $-1$ 或 0，所以合理的 Q 值通常在 $[-1/(1-\gamma),0]$ 内。在迷宫和足球任务上，`q_max` 应趋近 0，`q_min` 应趋近 $-100$。`cube-single` 的时域较短，`q_min` 可能收敛到 $-70$ 到 $-50$ 之间。

**三种算法都要注意**

- 原题为了简洁，在贝尔曼目标中省略了终止信号。实现时记得使用 `done`，真正终止后的未来价值贡献为零。
- 为节省计算，本次作业允许在每项任务中只交单个最佳随机种子的结果，种子可自选。正式研究通常应汇报多个随机种子的平均表现。
- 调试时可以暂时关闭 `@torch.compile`。扫描超参数时，课程组建议用一张 GPU 并行跑 4 个智能体，单个智能体的训练速度通常不会明显降低。[运行说明](https://github.com/datawhalechina/easy-rl/blob/master/docs/offline-rl/README.md)提供了本地、Modal、并行任务和下载日志的示例。

<a id="s3"></a>

## 3　隐式 Q 学习

隐式 Q 学习（implicit Q-learning，IQL，Kostrikov 等，2022）用期望分位数回归（expectile regression）学习状态价值，再用优势加权回归（advantage-weighted regression）提取策略。

第一步让贝尔曼更新可以近似选取数据支持范围内的高价值动作，无需拿分布外的动作去查询 Q 函数。第二步把策略训练变成加权的监督学习，也就是加权行为克隆。两者结合使 IQL 通常比较稳定，调参也相对容易。

<a id="s3-1"></a>

### 3.1　算法

IQL 训练两个动作价值函数 $Q_1,Q_2$、一个状态价值函数 $V:\mathcal S\to\mathbb R$，以及一个高斯策略 $\pi$。两个 Q 函数用下一状态的 $V$ 构造目标。

$$
\mathcal L(Q)=\sum_{i=1}^{2}
\mathbb E_{(s,a,r,s')\sim\mathcal D}
\left[(Q_i(s,a)-r-\gamma V(s'))^2\right].
\tag{5}
$$

$V$ 用当前数据动作在两个目标网络上的较小 Q 值训练。

$$
\mathcal L(V)=\mathbb E_{(s,a)\sim\mathcal D}
\left[\ell_2^\tau\left(V(s)-\min_{i=1,2}\bar Q_i(s,a)\right)\right].
\tag{6}
$$

其中 $\ell_2^\tau(x)=|\tau-\mathbf 1\{x>0\}|x^2$，$\mathbf 1$ 为指示函数，$\tau\in[0.5,1)$。注意式（6）的残差方向是 $V-Q$。若 $V$ 低于目标，平方误差的权重是 $\tau$。若 $V$ 高于目标，权重是 $1-\tau$。当 $\tau>0.5$ 时，低估的代价更大，拟合得到的状态价值就向数据中较高的动作价值靠近。

策略训练采用优势加权回归

$$
\mathcal L(\pi)=\mathbb E_{(s,a)\sim\mathcal D}
\left[-\min\left(e^{\alpha A(s,a)},M\right)\log\pi(a\mid s)\right].
\tag{7}
$$

$$
A(s,a)=\min_{i=1,2}Q_i(s,a)-V(s).
\tag{8}
$$

式（8）使用当前的 Q 网络。逆温度 $\alpha>0$ 控制优势加权的强度。给指数权重设置上限 $M$，可以避免少数极大权重主导策略损失。通常取 $M=100$。

IQL 的两个主要超参数各控制一种选择。

- **期望分位数 $\tau$**　取 0.5 时，对应按数据中的动作分布做平均的 SARSA 式更新。逐渐靠近 1 时，更新更接近在数据支持的动作中取最大值。
- **逆温度 $\alpha$**　取 0 时，各个样本等权，退化为行为克隆。忽略权重截断时，增大逆温度会让高优势动作越来越受重视，趋向贪心选择。实际训练中的 $M$ 限制了这种差异。

IQL 比 SAC+BC 多一个主要超参数，实践中往往对超参数变化没那么敏感。这次作业固定 $\tau=0.9$，只调 $\alpha$。

<a id="s3-2"></a>

### 3.2　实现与实验

在 [`src/agents/iql_agent.py`](https://github.com/datawhalechina/easy-rl/blob/master/docs/offline-rl/src/agents/iql_agent.py) 中补全 `TODO`。默认参数见 [`src/configs/iql_config.py`](https://github.com/datawhalechina/easy-rl/blob/master/docs/offline-rl/src/configs/iql_config.py)。建议先试 $\alpha\in\{1,3,10\}$。

**必做实验一**　在 `cube-single` 上训练 100 万步，成功率须超过 60%。

```bash
uv run src/scripts/run.py --run_group=q2 --base_config=iql \
  --env_name=cube-single-play-singletask-task1-v0 --seed=0 --alpha=3
```

**必做实验二**　在 `antsoccer-arena` 上训练 100 万步，成功率须超过 5%。

```bash
uv run src/scripts/run.py --run_group=q2 --base_config=iql \
  --env_name=antsoccer-arena-navigate-singletask-task1-v0 --seed=0 --alpha=3
```

**可选调试**　在 `antmaze-medium` 上训练 100 万步，成功率目标为超过 70%。若实现正确、$\alpha$ 合适、其他参数使用默认值，通常在 20 万步时就能超过 60%。

```bash
uv run src/scripts/run.py --run_group=q2 --base_config=iql \
  --env_name=antmaze-medium-navigate-singletask-task1-v0 --seed=0 --alpha=3
```

**本题交付物**

- IQL 实现，以及两个必做任务上各自最佳运行的日志。
- 报告中给出两项最佳运行的训练曲线，横轴为训练步数，纵轴为成功率。
- 在 `cube-single` 上自选至少 3 个不同的 $\alpha$，给出各自的训练曲线。
- 用 **1 至 2 句话**比较 SAC+BC 与 IQL 在最佳表现、对 $\alpha$ 的敏感程度这两方面有什么不同。

<a id="s4"></a>

## 4　基于流策略的离线强化学习

前两种算法都学习单峰高斯策略。即使一个任务存在确定性的最优策略，训练过程中也可能需要表达多种不同的动作选择。

一方面，离线强化学习除了追求高回报，还会显式或隐式地要求学到的策略接近行为策略。如果同一种状态下有多种截然不同的好动作，单峰高斯很难同时表示它们。另一方面，我们常会在离线预训练后，用在线交互继续微调策略。保留数据里多种有用的行为模式，有助于后续探索。

这一部分要实现的是流 Q 学习（flow Q-learning，FQL，Park 等，2025b）。先看一个直接的做法 FBRAC，理解它遇到的困难，再看 FQL 怎样解决这个问题。**FBRAC 用于解释原理，无需单独实现或提交。**

<a id="s4-1"></a>

### 4.1　初步尝试 FBRAC

基于流的行为正则化演员评论员算法（FBRAC，Wang 等，2023，Park 等，2025b）把 SAC+BC 中的行为克隆损失换成流匹配损失，训练既追求高回报又接近数据分布的流策略。

除了两个 Q 函数，还要学习一个随时间变化的向量场 $v:\mathcal S\times\mathbb R^d\times[0,1]\to\mathbb R^d$。从标准高斯分布中抽取噪声 $z\sim\mathcal N(0,I_d)$，其中 $I_d$ 是 $d$ 阶单位矩阵。给定状态 $s$，用欧拉法从时间 0 积分到 1，共走 $F=10$ 步。把由向量场定义的常微分方程（ODE）的数值解记为 $\pi_v(s,z)$。这样就能把高斯噪声变成目标动作分布的样本。

为简化公式，以下用 $\mathbb E_{\mathcal D,z}$ 表示对相应的数据样本和独立的标准高斯噪声取期望。训练 Q 时，数据样本为 $(s,a,r,s')$。训练策略时，只需 $(s,a)$。若另有下标 $t$，还要独立地从 $[0,1]$ 均匀抽取时间 $t$。

$$
\mathcal L(Q)=\sum_{i=1}^{2}\mathbb E_{\mathcal D,z}
\left[(Q_i(s,a)-y)^2\right].
\tag{9}
$$

$$
y=r+\frac{\gamma}{2}\sum_{j=1}^{2}\bar Q_j(s',\pi_v(s',z)).
\tag{10}
$$

式（10）的下一动作要通过求解 ODE 得到。流策略本身的训练目标为

$$
\mathcal L(v)=\mathbb E_{\mathcal D,z,t}\left[
-\frac12\sum_{i=1}^{2}Q_i(s,\pi_v(s,z))
+\frac{\alpha}{d}\|v(s,\tilde a,t)-(a-z)\|_2^2\right].
\tag{11}
$$

$$
\tilde a=(1-t)z+ta.
\tag{12}
$$

第一项让生成的动作获得更高 Q 值。第二项沿着噪声 $z$ 到数据动作 $a$ 的直线路径，学习对应的速度 $a-z$。$\alpha$ 调节流匹配这一项的强度。

实际困难来自第一项。对 $v$ 的参数求梯度时，要从最终动作沿着整段 ODE 求解过程反向传播。这属于通过时间反向传播（BPTT）。沿途需要连乘许多雅可比矩阵，数量会随网络层数和积分步数的乘积增长，既耗费计算，也可能引起训练不稳定。

<a id="s4-2"></a>

### 4.2　FQL 怎样避开沿积分过程反向传播

FQL（Park 等，2025b）为行为流策略增加了一个**单步策略**。它是普通的前馈网络，输入状态和噪声，一次前向计算就输出一个动作。

![左图为 FBRAC 沿整个流反向传播，右图为 FQL 以单步策略连接行为流与 Q 函数](./img/hw5/fql.png)

左图中，FBRAC 让同一个流策略兼顾 Q 值最大化和行为流匹配。右图中，FQL 让行为流策略学习数据里的动作分布，再让单步策略同时提高 Q 值、模仿行为流策略的输出。后面这项训练称为行为蒸馏。

两条策略使用同一个噪声样本。即使状态固定，单步网络在不同噪声下也可以输出不同动作，因而有能力表示多峰分布。优化 Q 值时只需对单步网络反向传播。更多解释见 Park 等（2025b）论文第 3 节。

<a id="s4-3"></a>

### 4.3　算法

FQL 训练两个动作价值函数 $Q_1,Q_2$、由向量场 $v$ 定义的行为流策略 $\pi_v$，以及前馈网络表示的单步策略 $\pi_\omega:\mathcal S\times\mathbb R^d\to\mathbb R^d$。

**行为流策略**只用标准流匹配损失做行为克隆。

$$
\mathcal L(v)=
\mathbb E_{\mathcal D,z,t}
\left[\frac1d\|v(s,\tilde a,t)-(a-z)\|_2^2\right].
\tag{13}
$$

$$
\tilde a=(1-t)z+ta.
\tag{14}
$$

**Q 函数**仍然最小化贝尔曼误差。

$$
\mathcal L(Q)=\sum_{i=1}^{2}
\mathbb E_{\mathcal D,z}\left[(Q_i(s,a)-y)^2\right].
\tag{15}
$$

$$
y=r+\frac{\gamma}{2}\sum_{j=1}^{2}
\bar Q_j(s',\pi_\omega(s',z)).
\tag{16}
$$

这里用单步策略 $\pi_\omega$ 生成下一动作。对照式（10），两式中的策略下标不同。

**单步策略**要在提高动作价值的同时，尽量复现行为流策略在相同状态和噪声下的输出。

$$
\mathcal L(\pi_\omega)=\mathbb E_{\mathcal D,z}\left[
-\frac12\sum_{i=1}^{2}Q_i(s,\pi_\omega(s,z))
+\frac{\alpha}{d}\|\pi_\omega(s,z)-\pi_v(s,z)\|_2^2
\right].
\tag{17}
$$

第二项中的 $\pi_v(s,z)$ 由 ODE 积分得到，作为蒸馏目标。**计算这一项时，梯度不传回 $\pi_v$。** 第一项仅通过单步策略优化动作，因而避开了 BPTT。这里的 $\alpha$ 控制蒸馏强度，通常需要为每个任务分别调节。

<a id="s4-4"></a>

### 4.4　实现与实验

在 [`src/agents/fql_agent.py`](https://github.com/datawhalechina/easy-rl/blob/master/docs/offline-rl/src/agents/fql_agent.py) 中补全 `TODO`。网络和默认参数见 [`src/configs/fql_config.py`](https://github.com/datawhalechina/easy-rl/blob/master/docs/offline-rl/src/configs/fql_config.py)。

**必做实验一**　`cube-single` 在第 100 万步的**最终成功率**须超过 80%。

```bash
uv run src/scripts/run.py --run_group=q3 --base_config=fql \
  --env_name=cube-single-play-singletask-task1-v0 --seed=0 --alpha=30
```

**必做实验二**　`antsoccer-arena` 在 100 万步以内的**最佳成功率**须超过 30%。

```bash
uv run src/scripts/run.py --run_group=q3 --base_config=fql \
  --env_name=antsoccer-arena-navigate-singletask-task1-v0 --seed=0 --alpha=3
```

**可选调试**　`antmaze-medium` 在第 100 万步的最终成功率目标为超过 80%。实现正确、$\alpha$ 合适、其他参数采用默认值时，通常在 20 万步时就能超过 80%。

```bash
uv run src/scripts/run.py --run_group=q3 --base_config=fql \
  --env_name=antmaze-medium-navigate-singletask-task1-v0 --seed=0 --alpha=3
```

**本题交付物**

- FQL 实现，以及两个必做任务上各自最佳运行的日志。
- 报告中给出两项最佳运行的训练曲线，横轴为训练步数，纵轴为成功率。

**调参与实现提示**

- `cube-single` 的 $\alpha$ 可以从 $\{30,100,300,1000\}$ 开始。`antsoccer-arena` 和 `antmaze-medium` 可以从 $\{1,3,10,30\}$ 开始。与 SAC+BC 一样，这些建议假定损失在动作维上取均值。最优值可能随实现而变化。
- 调参时监控数据集动作与单步策略动作之间的 MSE，同时检查 `q_min`、`q_max` 等统计量。
- 将流策略生成的动作送入 Q 函数之前，把动作裁剪到 $[-1,1]$。但在式（17）的**蒸馏项中，保留单步策略未经裁剪的输出**。否则，当动作越界时，裁剪可能使策略失去纠正越界所需的梯度。
- 训练完成后使用的策略是 $\pi_\omega$。评估和贝尔曼更新都用单步策略，行为流策略 $\pi_v$ 用来提供蒸馏目标。
- 在 `antsoccer-arena` 上，使用式（16）中两个目标 Q 值的**平均值**对取得好成绩很重要。不要改成取最小值。

<a id="s5"></a>

## 5　提交代码与实验记录

在每一题的两个必做环境中，分别按成功率挑出最佳运行。将选出的 6 份运行结果放进 `exp/`，严格按照下面的名称重命名。`src/` 需要保留所有 `.py` 文件，文件名和目录结构与原始代码一致。

**`submit.zip` 必须小于 100 MB。** 解压后，`exp/` 和 `src/` 应当直接位于根目录。下面的省略号表示原代码中还要保留的其他文件。

```text
submit.zip
├── exp/
│   ├── q1/
│   │   ├── antsoccer-arena/
│   │   │   ├── agent.pt
│   │   │   ├── eval.csv
│   │   │   ├── flags.json
│   │   │   ├── log.pkl
│   │   │   └── train.csv
│   │   └── cube-single/
│   │       ├── agent.pt
│   │       ├── eval.csv
│   │       ├── flags.json
│   │       ├── log.pkl
│   │       └── train.csv
│   ├── q2/
│   │   ├── antsoccer-arena/
│   │   │   ├── agent.pt
│   │   │   ├── eval.csv
│   │   │   ├── flags.json
│   │   │   ├── log.pkl
│   │   │   └── train.csv
│   │   └── cube-single/
│   │       ├── agent.pt
│   │       ├── eval.csv
│   │       ├── flags.json
│   │       ├── log.pkl
│   │       └── train.csv
│   └── q3/
│       ├── antsoccer-arena/
│       │   ├── agent.pt
│       │   ├── eval.csv
│       │   ├── flags.json
│       │   ├── log.pkl
│       │   └── train.csv
│       └── cube-single/
│           ├── agent.pt
│           ├── eval.csv
│           ├── flags.json
│           ├── log.pkl
│           └── train.csv
├── src/
│   ├── agents/
│   │   ├── ...
│   │   ├── fql_agent.py
│   │   ├── iql_agent.py
│   │   ├── sacbc_agent.py
│   │   └── ...
│   └── ...
├── pyproject.toml
├── uv.lock
└── README.md
```

在 Gradescope 分开提交两份材料。

| 提交入口 | 上传内容 |
| --- | --- |
| **HW5 Code** | 包含代码、6 份运行日志与模型文件的 `submit.zip` |
| **HW5 Report** | PDF 格式的实验报告 |

**报告自查**

- [ ] SAC+BC、IQL、FQL 各在两个必做环境上的最佳训练曲线，共 6 条。每条曲线都能看出训练步数和成功率。
- [ ] 在 `cube-single` 上，SAC+BC 和 IQL 各有至少 3 个不同 $\alpha$ 的训练曲线。
- [ ] 用 1 至 2 句话比较 SAC+BC 和 IQL 的最佳表现及对 $\alpha$ 的敏感性。

<a id="refs"></a>

## 参考文献

1. Scott Fujimoto、Shixiang Shane Gu（2021）. *A Minimalist Approach to Offline Reinforcement Learning*. NeurIPS.
2. Scott Fujimoto、Herke van Hoof、David Meger（2018）. *Addressing Function Approximation Error in Actor-Critic Methods*. ICML.
3. Tuomas Haarnoja、Aurick Zhou、Pieter Abbeel、Sergey Levine（2018a）. *Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor*. ICML.
4. Tuomas Haarnoja、Aurick Zhou、Kristian Hartikainen、G. Tucker、Sehoon Ha、Jie Tan、Vikash Kumar、Henry Zhu、Abhishek Gupta、Pieter Abbeel、Sergey Levine（2018b）. *Soft Actor-Critic Algorithms and Applications*. arXiv 1812.05905.
5. Ilya Kostrikov、Ashvin Nair、Sergey Levine（2022）. *Offline Reinforcement Learning with Implicit Q-Learning*. ICLR.
6. Timothy P. Lillicrap、Jonathan J. Hunt、Alexander Pritzel、Nicolas Manfred Otto Heess、Tom Erez、Yuval Tassa、David Silver、Daan Wierstra（2016）. *Continuous Control with Deep Reinforcement Learning*. ICLR.
7. Seohong Park、Kevin Frans、Benjamin Eysenbach、Sergey Levine（2025a）. *OGBench: Benchmarking Offline Goal-Conditioned RL*. ICLR.
8. Seohong Park、Qiyang Li、Sergey Levine（2025b）. *Flow Q-Learning*. ICML.
9. Zhendong Wang、Jonathan J. Hunt、Mingyuan Zhou（2023）. *Diffusion Policies as an Expressive Policy Class for Offline Reinforcement Learning*. ICLR.

起始代码取自[伯克利课程仓库的 HW5 目录](https://github.com/berkeleydeeprlcourse/homework_spring2026/tree/59e40fc035374fd9b29195a4c3bef02690b515b5/hw5)，随附[原始 MIT 许可证](https://github.com/datawhalechina/easy-rl/blob/master/docs/offline-rl/LICENSE)。本页的两幅插图分别来自英文原题第 1、7 页。
