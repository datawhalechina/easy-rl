# GRPO

作业 4　大语言模型强化学习

**加州大学伯克利分校 CS 185/285｜深度强化学习、决策与控制｜2026 年春季**

**截止时间为 4 月 1 日 23:59**（原文未注明时区）。

[英文原版 PDF](https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/homeworks/hw4.pdf) · [作业起始代码](https://github.com/berkeleydeeprlcourse/homework_spring2026/tree/59e40fc035374fd9b29195a4c3bef02690b515b5/hw4)

<a id="s1"></a>

## 1　简介

本次作业的目标是了解现代大语言模型（LLM）的强化学习后训练在实践中如何运作。你将实现利用结果奖励微调基础语言模型所需的关键算法组件，再通过一组小规模对照实验，比较 GR-REINFORCE 和 GRPO。

请从 [GitHub 上的 `hw4` 目录](https://github.com/berkeleydeeprlcourse/homework_spring2026/tree/59e40fc035374fd9b29195a4c3bef02690b515b5/hw4) 获取起始代码。

本次作业的全部实验都已配置为在 Modal 上使用 H100 GPU 运行。课程提供的 Modal 额度应当绰绰有余。只要实现正确，模型表现的提升应该足够稳定，无须用多个随机种子重复实验。建议本次作业使用的额度少于课程 Modal 总额度的三分之一，约合 40 个 H100 GPU 小时。实际上，约 8 个 H100 GPU 小时就能完成本次作业。建议尽早开始。

**你需要完成的工作**

- 实现对数概率计算、小批量划分、优势归一化、GR-REINFORCE 和 GRPO。
- 完成四项必做训练实验。
- 分析 WandB 中记录的指标和模型生成样例。
- 在运行速度很快的 `format_copy` 任务上开展小规模 GRPO 超参数研究。
- 提交一份简短报告和实验运行产物。

### 目录

1. [简介](#s1)
2. [理论](#s2)
   - [2.1 问题设定与记号](#s2-1)
   - [2.2 组相对优势](#s2-2)
   - [2.3 近似 KL 正则化](#s2-3)
   - [2.4 GR-REINFORCE 的目标函数](#s2-4)
   - [2.5 GRPO 的目标函数](#s2-5)
   - [2.6 同策略 GR-REINFORCE 与 GRPO 的样本复用](#s2-6)
3. [配置 Modal](#s3)
   - [3.1 一次性配置](#s3-1)
   - [3.2 Modal 后台运行方式](#s3-2)
4. [代码库概览](#s4)
   - [4.1 推荐实现顺序](#s4-1)
5. [任务与奖励](#s5)
   - [5.1 任务一 · 格式化复制](#s5-1)
   - [5.2 任务二 · 高难度数学题](#s5-2)
6. [实现检查清单](#s6)
7. [必做实验](#s7)
   - [7.1 格式化复制 + GRPO](#s7-1)
   - [7.2 格式化复制 + GR-REINFORCE](#s7-2)
   - [7.3 高难度数学题 + GR-REINFORCE](#s7-3)
   - [7.4 高难度数学题 + GRPO](#s7-4)
   - [7.5 数学任务的命令为什么这样配置](#s7-5)
8. [预期表现与 WandB 诊断](#s8)
   - [8.1 重点关注的指标](#s8-1)
   - [8.2 正常实验的表现](#s8-2)
9. [格式化复制任务上的 GRPO 超参数研究](#s9)
10. [报告内容](#s10)
11. [提交要求](#s11)
    - [11.1 提交代码与实验产物](#s11-1)
    - [11.2 提交报告](#s11-2)

<a id="s2"></a>

## 2　理论

<a id="s2-1"></a>

### 2.1　问题设定与记号

用 $x$ 表示提示（prompt），用 $y=(y_1,\ldots,y_T)$ 表示采样得到的一条回答（completion）。可训练策略记作 $\pi_\theta$，冻结的参考策略记作 $\pi_{\mathrm{ref}}$。对采样回答给出的标量奖励为 $r(x,y)$。本次作业使用可验证奖励，即根据最终生成的回答文本自动计算奖励。

对每个提示 $x_i$，我们采样一组共 $G$ 条回答 $y_{i,1},\ldots,y_{i,G}$。组内归一化对本次作业的两种算法都很重要，作为基线的 GR-REINFORCE 也需要它。

> **命名说明**
>
> 本文将提供的 `reinforce` 实现称为 **GR-REINFORCE**，以强调它使用了组相对优势和 KL 正则化。代码和命令行选项仍使用 `reinforce`，只有作业说明采用这个更明确的名称。

<a id="s2-2"></a>

### 2.2　组相对优势

对一个提示 $x_i$，设组内 $G$ 条采样回答分别获得奖励 $r_{i,1},\ldots,r_{i,G}$。按 GRPO 的组内归一化方式，定义

$$
\begin{aligned}
\mu_i&=\frac{1}{G}\sum_{j=1}^{G}r_{i,j},\\
\sigma_i&=\sqrt{\frac{1}{G}\sum_{j=1}^{G}(r_{i,j}-\mu_i)^2},\\
A_{i,j}&=\frac{r_{i,j}-\mu_i}{\sigma_i+\varepsilon}.
\end{aligned}
$$

这样，每条采样回答都对应一个标量优势值。回答的表现高于组内平均水平时，优势为正，低于平均水平时，优势为负。

<a id="s2-3"></a>

### 2.3　近似 KL 正则化

两种算法都通过正则化来限制可训练策略偏离冻结参考策略的程度。固定解码上下文 $s$，令 $a$ 为采样得到的下一个词元（token），定义

$$
\Delta(a)=\log\pi_{\mathrm{ref}}(a\mid s)-\log\pi_\theta(a\mid s).
$$

在该上下文中，精确的 KL 散度为

$$
\begin{aligned}
&\mathrm{KL}\big(\pi_\theta(\cdot\mid s)\,\|\,\pi_{\mathrm{ref}}(\cdot\mid s)\big)\\
&=\mathbb E_{a\sim\pi_\theta(\cdot\mid s)}
[\log\pi_\theta(a\mid s)-\log\pi_{\mathrm{ref}}(a\mid s)].
\end{aligned}
$$

代码中不对整个词表计算这个精确值。我们使用基于采样词元的估计量

$$
\hat k(a)=e^{\Delta(a)}-\Delta(a)-1.
$$

**为什么它能估计 KL 散度？** 当 $a\sim\pi_\theta(\cdot\mid s)$ 时，

$$
\mathbb E\left[e^{\Delta(a)}\right]
=\sum_a\pi_\theta(a\mid s)
\frac{\pi_{\mathrm{ref}}(a\mid s)}{\pi_\theta(a\mid s)}
=\sum_a\pi_{\mathrm{ref}}(a\mid s)=1.
$$

因此，

$$
\begin{aligned}
\mathbb E[\hat k(a)]
&=\mathbb E[e^{\Delta(a)}-\Delta(a)-1]\\
&=-\mathbb E[\Delta(a)]\\
&=\mathbb E[\log\pi_\theta(a\mid s)-\log\pi_{\mathrm{ref}}(a\mid s)]\\
&=\mathrm{KL}\big(\pi_\theta(\cdot\mid s)\,\|\,\pi_{\mathrm{ref}}(\cdot\mid s)\big).
\end{aligned}
$$

所以，$\hat k(a)$ 是用采样词元估计 KL 散度的无偏估计量。

**为什么不直接使用更简单的 $-\Delta(a)$？** 它确实也是无偏的。不过，尽管 KL 散度始终非负，单个样本的 $-\Delta(a)$ 却可能为负。例如，当前策略给采样词元分配的概率已经低于参考策略时，$\Delta(a)>0$，于是 $-\Delta(a)<0$。如果直接把 $-\Delta(a)$ 用作逐词元惩罚，有些词元就会贡献一个负的惩罚项，相当于获得奖励。KL 项的作用是抑制任一方向上对参考策略的偏离。用这个带符号的量作为散度在局部的替代指标，就不太自然。

估计量 $\hat k(a)=e^{\Delta(a)}-\Delta(a)-1$ 在保持期望不变的同时解决了这个问题。令

$$
x=e^{\Delta(a)}=\frac{\pi_{\mathrm{ref}}(a\mid s)}{\pi_\theta(a\mid s)}.
$$

则 $\hat k(a)=x-\log x-1$。对任意 $x>0$，都有

$$
x-\log x-1\ge 0,
$$

且仅当 $x=1$ 时等号成立。这样，每个采样词元的贡献都是非负的。两种策略给这个词元分配的概率完全一致时，贡献恰好为零。概率比偏离 1 越远，贡献就越大。因此，$\hat k(a)$ 更接近我们想要的逐词元散度信号，而 $-\Delta(a)$ 虽然无偏，单次取值却很容易变成负数。

本次作业会对采样回答中的词元取上述估计量的平均值。计算时要用掩码筛选有效位置，所得结果是词元级 KL 散度的采样近似，并未对整个词表精确求和。

<a id="s2-4"></a>

### 2.4　GR-REINFORCE 的目标函数

本次作业的 GR-REINFORCE 基线使用上面定义的组内归一化优势 $A_i$。对一条采样回答 $y_i=(y_{i,1},\ldots,y_{i,T_i})$，定义回答序列内的平均词元对数概率为

$$
\bar\ell_i(\theta)=\frac{1}{T_i}\sum_{t=1}^{T_i}
\log\pi_\theta(y_{i,t}\mid x_i,y_{i,<t}).
$$

策略梯度项为

$$
L_{\mathrm{pg}}^{\text{GR-REINFORCE}}(\theta)=
-\frac1N\sum_{i=1}^N A_i\bar\ell_i(\theta).
$$

这个目标称为 REINFORCE，是因为它使用同策略（on-policy）策略梯度，不涉及离策略变体。加入 KL 正则项后，完整损失为

$$
L^{\text{GR-REINFORCE}}(\theta)=
L_{\mathrm{pg}}^{\text{GR-REINFORCE}}(\theta)
+\beta\,\widehat{\mathrm{KL}}(\pi_\theta\|\pi_{\mathrm{ref}}).
$$

在每条回答内部对词元的对数概率取平均，可以避免仅仅因为回答包含更多词元，就赋予长回答更大的权重。

<a id="s2-5"></a>

### 2.5　GRPO 的目标函数

GRPO 使用 PPO 式裁剪，将一次采样得到的数据（rollout）重复用于多次策略更新。记生成这批数据的策略为 $\pi_{\mathrm{old}}$。对第 $i$ 条回答的第 $t$ 个词元，定义重要性比率

$$
\rho_{i,t}(\theta)=
\frac{\pi_\theta(y_{i,t}\mid x_i,y_{i,<t})}
{\pi_{\mathrm{old}}(y_{i,t}\mid x_i,y_{i,<t})}.
$$

逐词元的裁剪目标为

$$
\min\Big(\rho_{i,t}(\theta)A_i,\,
\operatorname{clip}(\rho_{i,t}(\theta),1-\epsilon,1+\epsilon)A_i\Big).
$$

本次作业先在每条采样回答内部，对其所有回答词元的替代目标取平均，再对小批量里的各条回答取平均。

$$
L_{\mathrm{pg}}^{\mathrm{grpo}}(\theta)=
-\frac1N\sum_{i=1}^N\frac1{T_i}\sum_{t=1}^{T_i}
\min\Big(\rho_{i,t}(\theta)A_i,\,
\operatorname{clip}(\rho_{i,t}(\theta),1-\epsilon,1+\epsilon)A_i\Big).
$$

完整的 GRPO 损失为

$$
L^{\mathrm{grpo}}(\theta)=L_{\mathrm{pg}}^{\mathrm{grpo}}(\theta)
+\beta\,\widehat{\mathrm{KL}}(\pi_\theta\|\pi_{\mathrm{ref}}).
$$

<a id="s2-6"></a>

### 2.6　同策略 GR-REINFORCE 与 GRPO 的样本复用

这次作业的一个核心问题是比较严格的同策略更新和受控的样本复用。按作业给定的配置，GR-REINFORCE 的每个采样批次只用于一次优化器更新。GRPO 则在同一批数据上完成两轮 PPO 训练。

这意味着，当采样的提示数量相同时，GRPO 可以从每个采样批次中获得更多优化进展。在这套代码中，我们预期 GRPO 的样本效率高于 GR-REINFORCE，主要原因就在于此。

**推荐阅读（选读）**

GRPO 最早在论文《DeepSeekMath：推进开放语言模型数学推理的极限》中提出。如果想深入了解，还可以阅读 DrGRPO、DAPO 和 GSPO 的相关研究。完成作业无须阅读这些论文。

- [DeepSeekMath（GRPO）](https://arxiv.org/abs/2402.03300)
- [DrGRPO](https://arxiv.org/abs/2503.20783)
- [DAPO](https://arxiv.org/abs/2503.14476)
- [GSPO](https://arxiv.org/abs/2507.18071)

<a id="s3"></a>

## 3　配置 Modal

强烈建议在 Modal 上运行实验。`scripts/modal_train.py` 中的封装脚本默认使用 H100 GPU，并将实验数据持久保存在挂载到 `/vol` 的 Modal 存储卷中。

<a id="s3-1"></a>

### 3.1　一次性配置

在作业代码的根目录下运行以下命令。

```bash
uv sync
uv run modal token new
uvx wandb login
```

第一条命令在本地安装依赖。第二条完成 Modal 身份验证。第三条登录 WandB，以便训练任务能够远程记录日志，并在运行环境的本地文件系统中写入实验产物。

> **译注**　课程仓库中的作业根目录为 [`hw4/`](https://github.com/berkeleydeeprlcourse/homework_spring2026/tree/59e40fc035374fd9b29195a4c3bef02690b515b5/hw4)，其中包含 [`pyproject.toml`](https://github.com/berkeleydeeprlcourse/homework_spring2026/blob/59e40fc035374fd9b29195a4c3bef02690b515b5/hw4/pyproject.toml)、[`README.md`](https://github.com/berkeleydeeprlcourse/homework_spring2026/blob/59e40fc035374fd9b29195a4c3bef02690b515b5/hw4/README.md) 和 `scripts/`。下文的代码路径与训练命令均相对于这一级目录。

<a id="s3-2"></a>

### 3.2　Modal 后台运行方式

本次作业的所有训练命令都使用 `--detach`，运行方式如下。

- 任务在 Modal 的基础设施上启动。
- 本地终端仍会显示启动消息和状态信息。
- 启动后可以关闭终端，任务会继续在远端运行。
- 输出文件写入 `/vol/runs/...`。
- 可以在 Modal 网页界面和 WandB 中监控训练进度。

<a id="s4"></a>

## 4　代码库概览

开始实现之前，请按以下顺序阅读代码。这个顺序与一次训练迭代中的数据流向一致。

1. [`hw4/train.py`](https://github.com/berkeleydeeprlcourse/homework_spring2026/blob/59e40fc035374fd9b29195a4c3bef02690b515b5/hw4/hw4/train.py)
2. [`hw4/models/logprobs.py`](https://github.com/berkeleydeeprlcourse/homework_spring2026/blob/59e40fc035374fd9b29195a4c3bef02690b515b5/hw4/hw4/models/logprobs.py)
3. [`hw4/rollout/rollout_buffer.py`](https://github.com/berkeleydeeprlcourse/homework_spring2026/blob/59e40fc035374fd9b29195a4c3bef02690b515b5/hw4/hw4/rollout/rollout_buffer.py)
4. [`hw4/rl/reinforce.py`](https://github.com/berkeleydeeprlcourse/homework_spring2026/blob/59e40fc035374fd9b29195a4c3bef02690b515b5/hw4/hw4/rl/reinforce.py)
5. [`hw4/rl/grpo.py`](https://github.com/berkeleydeeprlcourse/homework_spring2026/blob/59e40fc035374fd9b29195a4c3bef02690b515b5/hw4/hw4/rl/grpo.py)
6. [`hw4/tasks/format_copy.py`](https://github.com/berkeleydeeprlcourse/homework_spring2026/blob/59e40fc035374fd9b29195a4c3bef02690b515b5/hw4/hw4/tasks/format_copy.py)
7. [`hw4/tasks/math_hard.py`](https://github.com/berkeleydeeprlcourse/homework_spring2026/blob/59e40fc035374fd9b29195a4c3bef02690b515b5/hw4/hw4/tasks/math_hard.py)
8. [`hw4/rollout/hf_sampler.py`](https://github.com/berkeleydeeprlcourse/homework_spring2026/blob/59e40fc035374fd9b29195a4c3bef02690b515b5/hw4/hw4/rollout/hf_sampler.py)

虽然不需要删除或重写任务文件中的内容，但仍然值得仔细阅读。这些文件明确规定了奖励怎样计算、评估时会记录哪些指标。

<a id="s4-1"></a>

### 4.1　推荐实现顺序

按以下顺序完成代码中的 TODO。

1. `compute_per_token_logprobs`、`build_completion_mask` 和 `approx_kl_from_logprobs`
2. `iter_minibatches`
3. `compute_group_advantages` 和 `maybe_normalize_advantages`
4. `Reinforce.update`
5. `GRPO.update`

顺序很重要。例如，这套代码中连 GR-REINFORCE 基线也依赖组相对优势，因此在开始调试它之前，应先实现 `compute_group_advantages`。

<a id="s5"></a>

## 5　任务与奖励

<a id="s5-1"></a>

### 5.1　任务一 · 格式化复制（`format_copy`）

这是一个很小的调试任务，目的是让你快速验证完整的强化学习流程。提示要求模型准确复制一个整数，并以 XML 格式输出。奖励由三项相加得到。

| 满足的条件 | 奖励 |
| --- | ---: |
| 预测的整数与目标整数完全一致 | +1.0 |
| 回答中包含 `<answer>` 标签 | +0.2 |
| 回答只包含严格符合格式的 XML | +0.1 |

这项任务特意设计得很简单，以便迅速暴露实现中的错误。

<a id="s5-2"></a>

### 5.2　任务二 · 高难度数学题（`math_hard`）

这是本次作业的主要任务。训练数据来自 MATH 数据集中筛选出的难度为 5 级的子集。默认评估使用一个固定选取的留出子集，共 512 个样本。系统提示要求模型只返回最终答案，格式为 `\boxed{NUMBER}`。

`math_hard` 的总奖励由以下各项相加得到。

| 满足的条件 | 奖励 |
| --- | ---: |
| 框内答案解析器提取出了正确的数字 | +1.0 |
| 回答中包含字面子串 `\boxed{` | +0.1 |
| 宽松的末尾数字解析器提取的数字正确，但框内答案解析器没有得到正确结果 | +0.1 |

**注意**　奖励设计在大语言模型强化学习中十分重要。在这次作业里，除了最终答案正确所得的奖励，其他奖励项也有助于促进探索。

<a id="s6"></a>

## 6　实现检查清单

编写代码时，请逐项核对。

- [ ] **词元对数概率**　将位置 $t-1$ 的 logits 与目标词元 $x_t$ 对齐。
- [ ] **回答掩码**　只对生成的回答词元计分，排除提示词元和填充位置。
- [ ] **近似 KL**　按照第 2 节的方法，计算带掩码的采样词元估计量。
- [ ] **小批量划分**　对 `RolloutBatch` 中所有张量字段使用一致的切片方式，调试用列表也须保持对齐。
- [ ] **优势**　先把奖励张量重排为 `[num_groups, group_size]`，再进行组内归一化。
- [ ] **GR-REINFORCE**　同策略采样的每批数据只遍历一轮。在每条回答内部对词元的对数概率取平均。
- [ ] **GRPO**　结合采样时缓存的对数概率做 PPO 裁剪，并返回所要求的训练指标。

> **本阶段的验收要求**
>
> 代码应能顺利运行第 7 节的全部四条命令，运行过程中不崩溃。WandB 中应能看到 `format_copy` 任务的奖励有明显提升。

<a id="s7"></a>

## 7　必做实验

必须完成以下四项实验。**不要对这些命令作任何修改**，Gradescope 的自动评分程序会检查对应的实验。请先运行 `format_copy` 的两条命令来调试实现。这两项实验运行很快，所需时间和算力都很少。

<a id="s7-1"></a>

### 7.1　必做实验 1 · 格式化复制 + GRPO

```bash
uv run modal run --detach scripts/modal_train.py -- \
  --task format_copy \
  --algo grpo \
  --output_dir /vol/runs/modal_format_copy_grpo \
  --steps 51 \
  --batch_size 8 \
  --group_size 6 \
  --min_new_tokens 1 \
  --max_new_tokens 24 \
  --lr 3e-5 \
  --ppo_epochs 2 \
  --minibatch_size 8 \
  --grad_accum_steps 6 \
  --clip_eps 0.2 \
  --kl_coef 0.05 \
  --max_grad_norm 0.5 \
  --wandb_enabled \
  --wandb_project llm-rl-hw4 \
  --wandb_name format_copy_grpo \
  --sample_markdown_log_interval 1 \
  --sample_log_interval 10 \
  --sample_log_n 6 \
  --eval_interval 50 \
  --save_interval 50 \
  --warmup_steps 10
```

<a id="s7-2"></a>

### 7.2　必做实验 2 · 格式化复制 + GR-REINFORCE

```bash
uv run modal run --detach scripts/modal_train.py -- \
  --task format_copy \
  --algo reinforce \
  --output_dir /vol/runs/modal_format_copy_reinforce \
  --steps 51 \
  --batch_size 8 \
  --group_size 6 \
  --min_new_tokens 1 \
  --max_new_tokens 24 \
  --lr 3e-5 \
  --minibatch_size 8 \
  --grad_accum_steps 6 \
  --kl_coef 0.05 \
  --max_grad_norm 0.5 \
  --wandb_enabled \
  --wandb_project llm-rl-hw4 \
  --wandb_name format_copy_reinforce \
  --sample_markdown_log_interval 1 \
  --sample_log_interval 10 \
  --sample_log_n 6 \
  --eval_interval 50 \
  --save_interval 50 \
  --warmup_steps 10
```

<a id="s7-3"></a>

### 7.3　必做实验 3 · 高难度数学题 + GR-REINFORCE

```bash
uv run modal run --detach scripts/modal_train.py -- \
  --task math_hard \
  --algo reinforce \
  --output_dir /vol/runs/modal_math_hard_reinforce \
  --steps 201 \
  --batch_size 8 \
  --group_size 8 \
  --min_new_tokens 8 \
  --max_new_tokens 512 \
  --max_prompt_tokens 512 \
  --temperature 0.8 \
  --top_p 0.95 \
  --lr 3e-5 \
  --minibatch_size 8 \
  --grad_accum_steps 8 \
  --max_grad_norm 0.5 \
  --kl_coef 0.05 \
  --wandb_enabled \
  --wandb_project llm-rl-hw4 \
  --wandb_name math_hard_reinforce \
  --sample_markdown_log_interval 1 \
  --sample_log_interval 10 \
  --sample_log_n 8 \
  --cuda_empty_cache_interval 50 \
  --eval_interval 100 \
  --save_interval 100
```

<a id="s7-4"></a>

### 7.4　必做实验 4 · 高难度数学题 + GRPO

```bash
uv run modal run --detach scripts/modal_train.py -- \
  --task math_hard \
  --algo grpo \
  --output_dir /vol/runs/modal_math_hard_grpo \
  --steps 501 \
  --batch_size 8 \
  --group_size 8 \
  --min_new_tokens 8 \
  --max_new_tokens 512 \
  --max_prompt_tokens 512 \
  --temperature 0.8 \
  --top_p 0.95 \
  --lr 3e-5 \
  --ppo_epochs 2 \
  --minibatch_size 8 \
  --grad_accum_steps 8 \
  --clip_eps 0.2 \
  --max_grad_norm 0.5 \
  --kl_coef 0.05 \
  --wandb_enabled \
  --wandb_project llm-rl-hw4 \
  --wandb_name math_hard_grpo \
  --sample_markdown_log_interval 1 \
  --sample_log_interval 10 \
  --sample_log_n 8 \
  --cuda_empty_cache_interval 50 \
  --eval_interval 100 \
  --save_interval 100
```

<a id="s7-5"></a>

### 7.5　数学任务的命令为什么这样配置

两条数学任务命令的配置有意保持相近。两者采用相同的采样批次大小、小批量大小、梯度累积设置和学习率。主要的算法区别是，GRPO 使用 `--ppo_epochs 2`，而 GR-REINFORCE 只对同策略数据遍历一轮。

这样设置便于进行对照实验。在前 200 次训练迭代中，通常可以预期 GRPO 的样本效率更高，因为它会对每个采样批次做两轮带裁剪的优化，而 GR-REINFORCE 只使用该批次一次。

再看数学任务中的 GR-REINFORCE 为什么是严格同策略的。`batch_size = 8`，`group_size = 8`，每批共采样 $8\times8=64$ 条回答。设置 `minibatch_size = 8` 后，这批数据分成 8 个小批量。`grad_accum_steps = 8` 表示先累积全部 8 个小批量上的梯度，之后才让优化器更新一次。因此，每个采样批次恰好对应一次优化器更新。

<a id="s8"></a>

## 8　预期表现与 WandB 诊断

<a id="s8-1"></a>

### 8.1　重点关注的指标

最重要的两个评估指标是

- `eval/format_copy_fraction_predicted_number_matches_target_integer_exactly`
- `eval/math_hard_test_subset_split_fraction_exact_match_using_boxed_answer_parser`

训练期间最主要的奖励指标是

- `rollout/mean_total_reward_across_all_completions_in_batch_and_groups`

判断训练进展时，优先查看以上三张曲线图。感兴趣的话，还可以查看以下指标。

- `train/approximate_kl_divergence_policy_vs_reference_mean_over_minibatches`
- `train/fraction_of_completion_tokens_where_ppo_ratio_was_clipped_mean_over_minibatches`（用于 GRPO）
- `train/gradient_global_norm_after_clipping_mean_over_optimizer_steps`

还要打开 WandB 中显示采样结果的面板。里面列出了提示、生成的回答、解析得到的答案、奖励和优势。查看这些具体样例，往往是判断强化学习更新是否合理的最快办法。

<a id="s8-2"></a>

### 8.2　正常实验的表现

成功的实验总体上应呈现以下趋势。

| 实验 | 预期趋势 | 调试参考下限 | 大致耗时 |
| --- | --- | --- | --- |
| Format Copy + GRPO | 奖励从接近 0 开始，常在第 10 步左右快速升高，结束时通常约为 1.3。评估精确匹配率通常接近 1.0 | 若最终评估精确匹配率明显低于 0.8，请排查实现 | 约 5 分钟 |
| Format Copy + GR-REINFORCE | 奖励从接近 0 开始，常在第 10 步左右快速升高，结束时通常约为 1.3。评估精确匹配率通常接近 1.0 | 若最终评估精确匹配率明显低于 0.8，请排查实现 | 约 5 分钟 |
| Math Hard 基线 | 强化学习开始前，评估精确匹配率约为 0.23，训练奖励约为 0.26 | 若训练前就远低于这些数值，请排查生成和答案解析过程 | 包含在每次实验中 |
| Math Hard + GR-REINFORCE（201 步） | 最终训练奖励约为 0.32，最终评估精确匹配率约为 0.31，也可能低至 0.29 | 若最终评估值低于约 0.27，请排查实现 | 约 2 小时 |
| Math Hard + GRPO（501 步） | 最终训练奖励高于 0.55，最终评估精确匹配率高于 0.37 | 若最终评估值低于约 0.35，请排查实现 | 约 5 小时 |

> **解读曲线时请注意**
>
> 相邻训练迭代的采样奖励可能大幅波动，这是正常现象。评估曲线应该明显更平滑。**比较算法时，应以评估曲线为准。**

<a id="s9"></a>

## 9　`format_copy` 任务上的 GRPO 超参数研究

除了四项必做实验，还要在 `format_copy` 上用 GRPO 做一组小规模消融实验。这个任务的运行成本很低，适合快速尝试多个变体。

至少要改变以下超参数。

- `ppo_epochs`
- `minibatch_size`，与 `grad_accum_steps` 配合调整
- `kl_coef`
- `clip_eps`

建议从默认的 `format_copy + grpo` 命令出发，**至少再做五次实验**。额外实验至少要包含以下五种设置。

1. 改变 `ppo_epochs`。
2. 减小 KL 系数。
3. 增大 KL 系数。
4. 改变裁剪阈值。
5. 将 `grad_accum_steps` 设为 1。此时，每个采样批次的优化器更新次数为 `ppo_epochs * (batch_size * group_size / minibatch_size)`。

尝试调整超参数，逐渐把取值推到性能开始下降的范围，从而找出能让训练稳定进行的合适配置区间。尽可能找到一组能与默认命令相当或略优于默认命令的设置。用 WandB 的记录支持你的结论。

> **消融实验的交付要求**
>
> 报告必须简明描述尝试过的每一次额外 `format_copy + grpo` 实验。说清改动了哪些超参数，训练奖励和评估表现怎样变化，以及 KL、裁剪比例（clip fraction）等其他重要 WandB 指标反映了什么。

<a id="s10"></a>

## 10　报告内容

在 Gradescope 的报告提交入口上传一份简短的 PDF 报告。可以直接粘贴 WandB 上的曲线图和生成样例。如果想让图表更美观，也可以自行绘制。

报告应回答以下五个问题。

1. **近似 KL。** 用一小段文字解释，为什么 $e^\Delta-\Delta-1$ 是本作业 KL 项的有效采样词元估计量？为什么在每个词元位置上遍历整个词表计算精确 KL，会消耗多得多的算力和内存？
2. **实现。** 简述完成各项 TODO 的顺序，并举出一个你在实现过程中解决的程序错误或疑惑。
3. **数学任务上的 GR-REINFORCE 与 GRPO。** 比较两项数学实验的 WandB 曲线。前 200 次迭代中，两种方法的表现有何差异？结合给定命令的配置方式，为什么这段比较值得关注？
4. **`format_copy` 上的 GRPO 消融实验。** 总结额外尝试的 GRPO 实验。哪些超参数影响最大？哪些设置使学习效果变差？你认为原因是什么？
5. **定性表现。** 从数学难题任务的 WandB 记录中选取一两个模型生成样例，展示你认为有启发性或出乎意料的表现。

<a id="s11"></a>

## 11　提交要求

<a id="s11-1"></a>

### 11.1　提交代码与实验产物

在自动评分入口提交时，需要同时提交完整的作业代码，以及由必做实验生成的精简版运行产物包。打包脚本支持部分提交。你可以先提交已经完成的实验，Gradescope 会为已有的实验评分，缺少的必做实验会被记为缺失，直到你在之后的提交中补齐。

**第一步　在 Modal 上生成精简提交包**

每次准备提交时，都先在 Modal 上生成提交包。每包含一个已完成的实验，就传入一次 `--run_dir`。完成全部四项必做实验后，使用以下命令。

```bash
uv run modal run scripts/modal_train.py::bundle_submission_remote -- \
  --run_dir /vol/runs/modal_format_copy_grpo \
  --run_dir /vol/runs/modal_format_copy_reinforce \
  --run_dir /vol/runs/modal_math_hard_grpo \
  --run_dir /vol/runs/modal_math_hard_reinforce \
  --output_dir /vol/submissions/hw4_gradescope_submission \
  --overwrite
```

**第二步　下载生成的 ZIP 文件到本地**

```bash
uv run modal volume get hw4-llm-rl-volume /submissions/hw4_gradescope_submission.zip .
```

**第三步　将代码和实验产物一起打包**

1. 在本地准备一份干净的作业代码副本。
2. 解压 `hw4_gradescope_submission.zip`。
3. 将代码目录 `hw4/` 与解压得到的 `hw4_gradescope_submission/` 并排放在同一父目录中。
4. 直接把这两个目录一起压缩，外面不要再套一层目录。把生成的 ZIP 文件上传到 Gradescope 的自动评分入口。

压缩前，推荐采用以下本地目录结构。

```text
Desktop/
  hw4/
    README.md
    hw4/
    scripts/
    ...
  hw4_gradescope_submission/
    format_copy_grpo/
    format_copy_reinforce/
    math_hard_grpo/
    math_hard_reinforce/
    submission_manifest.json
```

压缩后，上传文件的顶层应当直接包含这两个目录。

```text
hw4_submission.zip
  hw4/
    README.md
    hw4/
    scripts/
    ...
  hw4_gradescope_submission/
    ...
```

**压缩前不要在 `hw4/` 和 `hw4_gradescope_submission/` 外面再加一层文件夹。**

如果当前工作目录正是同时包含这两个目录的父目录，可以使用下面的命令。

```bash
zip -r hw4_submission.zip hw4 hw4_gradescope_submission \
  -x "hw4/.venv/*" "hw4/.git/*" "hw4/**/__pycache__/*" "*.pyc" ".DS_Store"
```

上传的代码压缩包中不要包含不必要的大目录，例如 `.venv/`、`__pycache__/`、下载的模型缓存或检查点中的适配器文件。

<a id="s11-2"></a>

### 11.2　提交报告

将报告 PDF 上传到 Gradescope 的报告提交入口。

### 最终交付检查清单

提交前请确认已完成以下各项。

- [ ] 完成四项必做实验。
- [ ] 完成 `format_copy` 上的额外 GRPO 消融实验。
- [ ] 写好简短报告，回答所有指定问题。
- [ ] 生成 `hw4_gradescope_submission.zip`。
- [ ] 将该包中的实验产物与完整代码一起打成一个 ZIP 文件，供自动评分使用。
- [ ] 分别将代码与实验产物 ZIP、报告 PDF 上传到 Gradescope 的两个作业入口。
