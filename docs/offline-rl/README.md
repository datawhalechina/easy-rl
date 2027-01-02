# 离线强化学习实战 · 起始代码

[在线阅读实战](https://datawhalechina.github.io/easy-rl/#/HW5) · [查看仓库内的题目](../HW5.md)

在 OGBench 的连续控制环境中，使用已有数据训练策略。三种算法共用 [训练与评估脚本](src/scripts/run.py)，请在对应的智能体文件里查找 `TODO(student)`。

| 算法 | 需要完成的部分 | 参数配置 |
| --- | --- | --- |
| [SAC+BC](src/agents/sacbc_agent.py) | Q 函数损失、带行为克隆约束的策略损失、目标网络更新 | [sacbc_config.py](src/configs/sacbc_config.py) |
| [IQL](src/agents/iql_agent.py) | 期望分位数回归、价值函数与策略损失、目标网络更新 | [iql_config.py](src/configs/iql_config.py) |
| [FQL](src/agents/fql_agent.py) | 评估动作采样、欧拉积分、Q 函数损失、流匹配与单步策略蒸馏、目标网络更新 | [fql_config.py](src/configs/fql_config.py) |

## 配置环境

`uv` 安装、WandB 登录和 Modal 基本用法见[模仿学习实战的环境配置说明](../imitation-learning/README.md)。本实战还需要 OGBench。请进入本仓库的 `docs/offline-rl/` 目录，再同步当前项目的依赖。

```bash
uv sync
```

以下命令均在 `docs/offline-rl/` 中运行，以 SAC+BC 在 `cube-single` 上的实验为例。先补全对应的算法，再启动训练。

## 在本地训练

```bash
uv run src/scripts/run.py --run_group=q1 --base_config=sacbc --env_name=cube-single-play-singletask-task1-v0 --seed=0
```

## 在 Modal 上训练

```bash
uv run modal run src/scripts/modal_run.py --run_group=q1 --base_config=sacbc --env_name=cube-single-play-singletask-task1-v0 --seed=0
```

- 如需更换 GPU 型号，或调整 CPU 数量和内存大小，请修改 [modal_run.py](src/scripts/modal_run.py) 中的资源配置。
- 使用 `modal run --detach` 可以让任务在后台继续运行。
- 如果任务被抢占，重新运行同一条命令即可从 `exp/` 中最近的检查点恢复。
- 若要用相同配置重新开始一次独立实验，可更换随机种子，或用 `--exp_name` 显式指定新的实验名称。

## 在一张 GPU 上并行运行四个任务

`--njobs=4` 表示并行启动四个任务。每个引号内的 `JOB` 标记一组独立参数，解析方式见 [run_njobs.py](src/scripts/run_njobs.py)。下面的示例同时改变了随机种子和 `alpha`。

```bash
uv run modal run src/scripts/modal_run.py --njobs=4 \
"JOB --run_group=q1 --base_config=sacbc --env_name=cube-single-play-singletask-task1-v0 --seed=0 --alpha=30" \
"JOB --run_group=q1 --base_config=sacbc --env_name=cube-single-play-singletask-task1-v0 --seed=1 --alpha=100" \
"JOB --run_group=q1 --base_config=sacbc --env_name=cube-single-play-singletask-task1-v0 --seed=2 --alpha=300" \
"JOB --run_group=q1 --base_config=sacbc --env_name=cube-single-play-singletask-task1-v0 --seed=3 --alpha=1000"
```

## 从 Modal 下载日志和检查点

```bash
mkdir -p exp
uv run modal volume get hw5-offline-rl-volume / exp
```

代码来自伯克利 CS 185/285 课程，保留[原始 MIT 许可证](LICENSE)。
