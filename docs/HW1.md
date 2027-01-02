# 模仿学习实战

**加州大学伯克利分校 CS 185/285｜深度强化学习、决策与控制｜2026 年春季**

**课程原定截止时间为 2026 年 2 月 11 日 23:59**（原文未注明时区）。

[英文原题](https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/homeworks/hw1.pdf) · [模仿学习起始代码](https://github.com/datawhalechina/easy-rl/tree/master/docs/imitation-learning) · [环境配置与运行说明](https://github.com/datawhalechina/easy-rl/blob/master/docs/imitation-learning/README.md) · [第十八章 历史信息与多峰动作分布](https://datawhalechina.github.io/easy-rl/#/chapter22/chapter22)

[简介](#s1) · [MSE 实现与实验](#s2-1) · [流匹配实现与实验](#s3-1) · [参考文献](#refs)

<a id="s1"></a>

## 1　简介

在 Push-T 环境中，智能体需要把一个 T 形物体推到目标区域。你将用两种方法训练策略，让它根据当前观测一次预测接下来的多个动作。先用均方误差（MSE）训练一个直接输出整段动作的网络，再实现表达能力更强的流匹配策略。这种策略与 Chi 等（2025）提出的扩散策略有相似之处。

![Push-T 环境中智能体逐步把灰色 T 形物体推到绿色目标区域](./img/hw1/pusht.png)

**图 1　Push-T 环境。** 观测是一个 5 维状态向量，包含智能体的位置、T 形物体的位置和朝向。动作是一个 2 维向量，表示智能体要移动到的目标位置。图中从左到右，灰色物体逐渐与绿色目标区域重合。

| 任务 | 需要完成的部分 | 评估奖励 | 报告中要说明的内容 |
| --- | --- | --- | --- |
| [均方误差策略](#s2) | `MSEPolicy` 和主训练循环 | 至少 0.5 | 训练曲线与网络结构 |
| [流匹配策略](#s3) | `FlowMatchingPolicy`，复用训练循环 | 至少 0.7 | 训练曲线与两种策略的视频行为对比 |

两种策略各提交一次最佳运行的完整记录，包含评估视频。两份记录与代码一起打包，报告另外提交。具体文件结构见[第 4 节](#s4)。

**代码补充。** 起始代码中的 [`evaluate_policy`](https://github.com/datawhalechina/easy-rl/blob/master/docs/imitation-learning/src/imitation_learning/evaluation.py) 每次运行 100 个评估回合，先取每个回合出现过的最大奖励，再对 100 个数求平均，结果记为 `eval/mean_reward`。请用这个指标对照表中的奖励要求。

<a id="s2"></a>

## 2　用均方误差学习动作分块

动作分块（action chunking）让策略一次预测接下来若干步的动作，降低调用策略的频率。给定固定块长 $K$，策略 $\pi_\theta(A_t\mid o_t)$ 根据时刻 $t$ 的观测 $o_t$ 产生一个动作块

$$
A_t=(a_t,a_{t+1},\ldots,a_{t+K-1}).
$$

接下来开环执行这段动作。环境在时刻 $t$ 接收 $a_t$，在时刻 $t+1$ 接收 $a_{t+1}$，依次执行到 $a_{t+K-1}$。如果回合还在继续，策略才会读入最新观测 $o_{t+K}$，预测下一块。环境依然每一步更新一次，策略在一个块内沿用之前的预测。

把专家示范整理成观测与动作块的配对样本 $(o_t^{(j)},A_t^{(j)})$。设每批有 $B$ 个样本，网络的直接输出为 $\pi_\theta(o_t^{(j)})$。最简单的训练目标是让预测动作块接近专家动作块。

$$
\mathcal L_{\mathrm{MSE}}(\theta)=
\frac1B\sum_{j=1}^{B}
\left\|A_t^{(j)}-\pi_\theta(o_t^{(j)})\right\|_2^2.
\tag{1}
$$

<a id="s2-1"></a>

### 2.1　实现与实验

第一部分需要实现 MSE 策略和主训练循环。建议先读以下文件。所有路径都相对于 [`imitation-learning/`](https://github.com/datawhalechina/easy-rl/tree/master/docs/imitation-learning) 目录。

| 文件 | 需要了解的内容 |
| --- | --- |
| [`README.md`](https://github.com/datawhalechina/easy-rl/blob/master/docs/imitation-learning/README.md) | 配置 `uv`、登录 Weights & Biases（WandB）及可选的 Modal 运行方式 |
| [`src/imitation_learning/data.py`](https://github.com/datawhalechina/easy-rl/blob/master/docs/imitation-learning/src/imitation_learning/data.py) | 数据集类，以及 Push-T 数据的下载、解压与加载 |
| [`src/imitation_learning/model.py`](https://github.com/datawhalechina/easy-rl/blob/master/docs/imitation-learning/src/imitation_learning/model.py) | 策略基类 `BasePolicy`、损失函数和采样接口 |
| [`src/imitation_learning/evaluation.py`](https://github.com/datawhalechina/easy-rl/blob/master/docs/imitation-learning/src/imitation_learning/evaluation.py) | 评估函数 `evaluate_policy` 的调用方式，无需修改此文件 |
| [`src/imitation_learning/train.py`](https://github.com/datawhalechina/easy-rl/blob/master/docs/imitation-learning/src/imitation_learning/train.py) | 训练配置、数据加载器和待补全的主循环 |

**需要完成的工作**

1. 在 `model.py` 中补全 `MSEPolicy` 的 `TODO`。课程组建议先用一个简单的多层感知机（MLP），激活函数选 ReLU。
2. 在 `train.py` 的 `TODO` 处实现主训练循环。
3. 训练期间定期调用 `evaluate_policy`，将评估指标和视频记录到 WandB。训练结束时调用 `logger.dump_for_grading()`。**这两步都是评分要求。** 起始代码已经在训练循环占位处的下方写好了最后一次调用，请保留它。

**交付物**

- 可用的主训练循环和 MSE 策略。
- 一次成功训练的完整 WandB 日志，包含视频。MSE 策略的评估奖励应达到 **0.5 或更高**。
- 在简短的报告中给出表现最佳的 MSE 策略的两条曲线，分别展示损失和奖励随训练步数的变化。请根据数据自行绘图，不能直接截取 WandB 页面。
- 简述 MLP 的层数、隐藏层宽度和激活函数等结构信息。

**训练提示**

一个小型 MLP 在笔记本电脑 CPU 上通常几分钟就能训练完成。课程组建议使用 PyTorch 内置的 Adam 优化器（Kingma，2014），并尝试用 `torch.compile` 加速单步训练。除必需的评估指标外，还可以用 WandB 记录损失、训练速度等信息。

**代码补充。** 在包含 `imitation-learning/` 的目录下打开终端，先查看训练参数并登录 WandB。已在 `imitation-learning/` 中时可跳过第一行。

```bash
cd imitation-learning
uv run src/imitation_learning/train.py --help
uv run wandb login
```

补全第一部分后，可以按下面的方式启动训练。

```bash
uv run src/imitation_learning/train.py --policy-type mse --exp-name mse
```

默认配置中 `chunk_size=8`。此时一条观测有 5 个数，一次需要生成 8 个二维动作。`sample_actions` 的返回形状应为 `(B, 8, 2)`。训练时可以检查返回值是否和数据加载器给出的专家动作块形状一致。

<a id="s3"></a>

## 3　用流匹配学习动作分块

MSE 策略只用一次前向计算就能得到整段动作。遇到复杂的多峰分布时，这种直接回归的方式容易遇到困难。比如从物体左侧绕过去和从右侧绕过去可能都可行，平均两条轨迹却可能撞到物体。

流匹配（flow matching）学习一个以观测为条件的速度场，把起始噪声逐步变成类似专家示范的动作块。这与扩散策略的思路接近。课程组选用流匹配，是因为它较容易实现，在这类任务上通常也有较好的表现。

**训练时预测速度。** 取第 $j$ 个专家动作块 $A_t^{(j)}$，再采样一份形状相同的高斯噪声 $A_{t,0}^{(j)}\sim\mathcal N(0,I)$。对每个样本独立抽取流匹配时间 $\tau^{(j)}\sim\mathcal U(0,1)$，在噪声与专家动作块之间线性插值

$$
A_{t,\tau}^{(j)}
=\tau^{(j)}A_t^{(j)}+(1-\tau^{(j)})A_{t,0}^{(j)}.
$$

$\tau=0$ 时得到噪声，$\tau=1$ 时得到专家动作块。沿这条线段运动，目标速度为 $A_t^{(j)}-A_{t,0}^{(j)}$。让网络 $v_\theta$ 读入观测、插值后的动作块和当前流匹配时间，最小化速度预测误差

$$
\mathcal L_{\mathrm{FM}}(\theta)=\frac1B\sum_{j=1}^B
\left\|v_\theta\left(o_t^{(j)},A_{t,\tau}^{(j)},\tau^{(j)}\right)
-\left(A_t^{(j)}-A_{t,0}^{(j)}\right)\right\|_2^2.
\tag{2}
$$

**推理时生成动作块。** 此时没有专家动作可以用来插值。先抽取初始噪声 $A_{t,0}\sim\mathcal N(0,I)$，在给定观测 $o_t$ 的条件下，从 $\tau=0$ 积分到 $\tau=1$，求解常微分方程

$$
\frac{dA_{t,\tau}}{d\tau}=v_\theta(o_t,A_{t,\tau},\tau).
$$

最简单的数值解法是欧拉法。令积分步数为 $n$，每次向前走 $1/n$。

$$
A_{t,\tau+1/n}=A_{t,\tau}
+\frac1n v_\theta(o_t,A_{t,\tau},\tau).
\tag{3}
$$

从 $\tau=0$ 开始重复更新 $n$ 次，得到最终动作块 $A_{t,1}$，记作 $A_t$。再按第 2 节的方法开环执行。这里的 $n$ 也称为去噪步数。

**补充辨析。** 环境时间 $t$、流匹配时间 $\tau$ 和块长 $K$ 各有不同的含义。用默认配置举例，策略先固定同一条观测，做 10 次积分以生成一个动作块。随后环境才逐步接收该块中的 8 个动作。如果回合没有提前结束，执行完这 8 步后再读取新观测。

<a id="s3-1"></a>

### 3.1　实现与实验

这一部分只需在 [`model.py`](https://github.com/datawhalechina/easy-rl/blob/master/docs/imitation-learning/src/imitation_learning/model.py) 中补全 `FlowMatchingPolicy` 的 `TODO`，复用第一部分的训练循环。课程组建议沿用 MSE 策略的 MLP 结构。**记得把流匹配时间 $\tau$ 也传给网络。**

**代码补充。** 在 `imitation-learning/` 目录中，补全流匹配策略后可使用下列命令启动训练。

```bash
uv run src/imitation_learning/train.py --policy-type flow --exp-name flow
```

**交付物**

- 可用的训练循环和流匹配策略。
- 一次成功训练的完整 WandB 日志，包含视频。流匹配策略的评估奖励应达到 **0.7 或更高**。
- 在报告中给出表现最佳的流匹配策略的损失曲线和奖励曲线，横轴为训练步数。与第一部分一样，请自行绘图，不能直接使用 WandB 截图。
- 根据评估视频，简要描述流匹配策略和 MSE 策略的行为差别。例如，可以观察两种策略怎样接触物体、调整方向，以及目标区域附近还会不会反复推拉。以自己录到的行为为准。

<a id="s4"></a>

## 4　提交代码与实验记录

每种策略只保留表现最好的一次运行。起始代码生成的实验目录名通常包含随机种子、时间和实验名称，例如 `seed_42_20260119_161512_my_experiment_name`。打包时分别把这两个目录改名为 `mse` 和 `flow`，放到 `exp/` 下。

请复制**整份运行目录**，保留所有 `.wandb`、`.json`、`.mp4` 和 `.pkl` 文件。只交 `log.csv` 会缺少评分所需的视频和其他记录。`src/` 下要保留所有 Python 文件。

**原课提交格式。** 平时在 `docs/imitation-learning/` 中开发。若要提交到课程的 Gradescope，请在打包副本里将 `src/imitation_learning/` 改名为 `src/hw1_imitation/`，并将副本中 Python 文件的 `from imitation_learning.` 换成 `from hw1_imitation.`。下面是提交包的目录结构。

```text
submit.zip
├── exp/
│   ├── mse/
│   │   ├── log.csv
│   │   └── wandb/
│   │       └── ...
│   └── flow/
│       ├── log.csv
│       └── wandb/
│           └── ...
├── src/
│   └── hw1_imitation/
│       ├── __init__.py
│       ├── model.py
│       ├── train.py
│       ├── data.py
│       ├── evaluation.py
│       └── modal_train.py
├── pyproject.toml
├── uv.lock
└── README.md
```

**译注。** 原题的目录示意只列出了四个主要 Python 文件，同时要求保留全部 `.py` 文件。上面补列了官方起始代码中同目录的 `__init__.py` 和 `modal_train.py`。`exp/` 的层级和命名与原题一致。

在 Gradescope 分开提交两份材料。

| 提交入口 | 上传内容 |
| --- | --- |
| **HW1 Code** | 含源代码和两份最佳运行完整记录的 `submit.zip` |
| **HW1 Report** | 简短报告，包括两种策略各自的损失与奖励曲线、MLP 结构说明，以及基于视频的行为对比 |

<a id="refs"></a>

## 参考文献

1. Cheng Chi、Zhenjia Xu、Siyuan Feng、Eric Cousineau、Yilun Du、Benjamin Burchfiel、Russ Tedrake、Shuran Song（2025）. *Diffusion Policy: Visuomotor Policy Learning via Action Diffusion*. The International Journal of Robotics Research, 44(10–11), 1684–1704.
2. Diederik P. Kingma（2014）. *Adam: A Method for Stochastic Optimization*. arXiv 1412.6980.

图 1 来自英文原题第 1 页。起始代码取自[伯克利课程仓库的 HW1 目录](https://github.com/berkeleydeeprlcourse/homework_spring2026/tree/59e40fc035374fd9b29195a4c3bef02690b515b5/hw1)，随附[原始 MIT 许可证](https://github.com/datawhalechina/easy-rl/blob/master/docs/imitation-learning/LICENSE)。
