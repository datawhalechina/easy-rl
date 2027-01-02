# 组相对策略优化（GRPO）实战 · 起始代码

[在线阅读实战](https://datawhalechina.github.io/easy-rl/#/GRPO) · [查看仓库内的题目](../GRPO.md)

这套代码用 LoRA 微调大语言模型，比较 GR-REINFORCE 与 GRPO 在格式化复制和高难度数学题上的表现。默认由 [scripts/modal_train.py](scripts/modal_train.py) 在 Modal 上启动训练，使用一张 H100 GPU。

## 从哪里开始

按下表顺序查找 `TODO(student)`。模型收到的英文提示、回答格式、任务标识和日志字段与课程原版一致。

| 文件 | 需要完成的部分 |
| --- | --- |
| [models/logprobs.py](grpo/models/logprobs.py) | 对齐预测位置与目标词元，构造回答掩码，估计 KL 散度。 |
| [rollout/rollout_buffer.py](grpo/rollout/rollout_buffer.py) | 将采样结果划分为小批量，确保各字段使用同一组索引。 |
| [train.py](grpo/train.py) | 计算同一提示下的组相对优势，并按配置决定是否对整个批次做标准化。 |
| [rl/reinforce.py](grpo/rl/reinforce.py) | 实现单遍同策略更新所需的小批量计算。 |
| [rl/grpo.py](grpo/rl/grpo.py) | 实现逐词元概率比、裁剪目标和日志指标的计算。 |

## 配置环境

在本仓库的 `docs/grpo/` 目录下执行下面的配置和训练命令。项目使用 Python 3.12，远程镜像会安装训练依赖。

```bash
uv sync
uv run modal token new
uvx wandb login
```

第一条命令同步本地环境，后两条分别用于登录 Modal 和 WandB。训练命令中的 `--detach` 让任务在后台运行。请保留 `scripts/modal_train.py` 后单独的 `--`，其后的参数会传给训练脚本。

## 四组必做实验

建议先用 [格式化复制任务](grpo/tasks/format_copy.py) 检查采样、格式奖励和策略更新，再运行 [数学任务](grpo/tasks/math_hard.py)。以下命令沿用课程配置。运行前先补全对应的 `TODO`。

### 1. 格式化复制与 GRPO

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

### 2. 格式化复制与 GR-REINFORCE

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

### 3. 高难度数学题与 GR-REINFORCE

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

### 4. 高难度数学题与 GRPO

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

## 生成 Gradescope 提交材料

用 [打包脚本](grpo/gradescope_bundle.py) 汇总实验配置、指标和检查点元数据。每纳入一次已完成的实验，就传入一次 `--run_dir`。可以先打包部分结果，删去尚未完成的实验所对应的参数。缺少的必做实验暂不评分或记为零分，后续可补交。

下面的命令包含四次实验。`--overwrite` 会覆盖同名的输出目录和压缩包。

```bash
uv run modal run scripts/modal_train.py::bundle_submission_remote -- \
  --run_dir /vol/runs/modal_format_copy_grpo \
  --run_dir /vol/runs/modal_format_copy_reinforce \
  --run_dir /vol/runs/modal_math_hard_grpo \
  --run_dir /vol/runs/modal_math_hard_reinforce \
  --output_dir /vol/submissions/hw4_gradescope_submission \
  --overwrite
```

将生成的压缩包从 Modal 存储卷下载到本地。

```bash
uv run modal volume get hw4-llm-rl-volume /submissions/hw4_gradescope_submission.zip .
```

## 打包提交

平时在 `docs/grpo/` 中开发。若要提交到原课的 Gradescope，请只在打包副本中恢复课程目录和包名。

1. 解压 `hw4_gradescope_submission.zip`。在解压目录旁复制一份 `docs/grpo/`，将副本命名为 `hw4/`。
2. 在副本中把内层包 `grpo/` 改名为 `hw4/`，将各 Python 文件中的 `from grpo.` 改为 `from hw4.`。保留算法文件名 `rl/grpo.py`。
3. 在 `scripts/modal_train.py` 中把三个入口改为 `hw4.train`、`hw4.eval`、`hw4.gradescope_bundle`，并把 `pyproject.toml` 的包匹配规则改为 `include = ["hw4*"]`。
4. 将代码副本和实验产物一起压缩，上传到 Gradescope 的自动评分入口。

上传的压缩包顶层结构应如下所示。

```text
hw4_submission.zip
  hw4/
    ...
  hw4_gradescope_submission/
    ...
```

在包含这两个目录的父目录中运行以下命令。

```bash
zip -r hw4_submission.zip hw4 hw4_gradescope_submission \
  -x "hw4/.venv/*" "hw4/.git/*" "hw4/**/__pycache__/*" "*.pyc" ".DS_Store"
```

代码来自伯克利 CS 185/285 课程，保留[原始 MIT 许可证](LICENSE)。
