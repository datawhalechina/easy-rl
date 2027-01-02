# 模仿学习实战 · 起始代码

[在线阅读实战](https://datawhalechina.github.io/easy-rl/#/HW1) · [查看仓库内的题目](../HW1.md)

在 Push-T 环境中，策略根据当前观测一次预测一段动作。先用均方误差（MSE）训练一个直接预测动作块的策略，再用流匹配训练一个从噪声生成动作块的策略。默认配置下，每条观测有 5 个分量，每个动作块包含 8 个二维动作。

## 从哪里开始

| 文件 | 阅读和实现顺序 |
| --- | --- |
| [data.py](src/imitation_learning/data.py) | 查看示范数据如何划分为样本，以及状态和动作如何归一化。 |
| [model.py](src/imitation_learning/model.py) | 先实现 `MSEPolicy`，再实现 `FlowMatchingPolicy`。两者都需要提供 `compute_loss` 和 `sample_actions`。 |
| [train.py](src/imitation_learning/train.py) | 在 `run_training` 的 `TODO` 处补全主训练循环。保留结尾的 `logger.dump_for_grading()`。 |
| [evaluation.py](src/imitation_learning/evaluation.py) | 查看 `evaluate_policy` 如何执行动作块、记录视频和计算 `eval/mean_reward`。 |

## 安装和运行

本项目使用 [Astral](https://astral.sh) 开发的 `uv` 管理 Python 依赖和虚拟环境。它将 `pip`、`pipx`、`conda` 和 `virtualenv` 的多项常用功能整合到同一个命令行工具中。

如果尚未安装 `uv`，在终端执行以下命令。

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

安装完成后重新打开终端，让 `PATH` 的更新生效。进入本仓库的 `docs/imitation-learning/` 目录，在这里执行后续命令。

### 用 `uv run` 启动脚本

用 `uv run` 运行项目脚本，它会自动管理环境和依赖。需要增加依赖时使用 `uv add`，它会更新 `pyproject.toml` 和 `uv.lock`，并将依赖安装到虚拟环境中。

无需先完成策略，就可以查看训练参数。

```bash
uv run src/imitation_learning/train.py --help
```

### 登录 Weights & Biases

本实战用 [Weights & Biases（WandB）](https://wandb.ai) 跟踪实验、记录指标并可视化训练结果。首次训练前运行以下命令，按终端提示输入自己的 API 密钥。

```bash
uv run wandb login
```

### 本地训练

先补全对应的策略和训练循环。可以分别用下面两条命令启动实验。

```bash
uv run src/imitation_learning/train.py --policy-type mse --exp-name mse
uv run src/imitation_learning/train.py --policy-type flow --exp-name flow
```

在 `exp/` 下查看实验记录。比较两个策略时，请同时查看评估奖励和视频，以便判断执行一段动作后物体是否仍朝目标移动。

## 在 Modal 上训练（可选）

课程组测试时，在笔记本电脑的 CPU 上训练比使用 Modal 更快。完成这次实战通常用本地 CPU 即可。若想提前熟悉后续实验的远程环境，可以先注册 Modal 账号。原课程说明提到新账号可获得 30 美元赠送额度，实际额度以账号页面为准。

在 [modal_train.py](src/imitation_learning/modal_train.py) 中可以查看镜像和存储卷的配置。完成登录后，运行以下命令构建容器并启动远程训练。

```bash
uv run modal run src/imitation_learning/modal_train.py
```

远程脚本接受与本地训练脚本相同的参数。若本地已有 `~/.netrc`，脚本会将它复制到远程容器，供 WandB 登录使用。

### 查看并下载实验记录

远程脚本将 `hw1-imitation-volume` 挂载到 `/vol`，并将 WandB 目录设为 `/vol/wandb`。课程原版给出了以下两条命令，用于查看和下载存储卷中 `exp/` 下的实验记录。

```bash
uv run modal volume ls hw1-imitation-volume exp
```

将 `<experiment_name>` 替换为实际的实验目录名。

```bash
uv run modal volume get hw1-imitation-volume exp/<experiment_name>
```

**路径提示**　[train.py](src/imitation_learning/train.py) 默认将实验记录写到相对路径 `exp/`。使用远程训练时，请核对该路径是否位于挂载卷内。如果卷中没有 `exp/`，可先用 `uv run modal volume ls hw1-imitation-volume /` 查看实际目录。

代码来自伯克利 CS 185/285 课程，保留[原始 MIT 许可证](LICENSE)。
