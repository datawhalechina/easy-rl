"""在 Push-T 环境中评估策略并记录结果。"""

from __future__ import annotations

import io
import os
import tempfile
from pathlib import Path

import gym_pusht  # noqa: F401
import gymnasium as gym
import imageio.v2 as imageio
import numpy as np
import torch
import wandb
import shutil
from PIL import Image

from imitation_learning.data import Normalizer
from imitation_learning.model import BasePolicy
import copy
from typing import Any

ENV_ID = "gym_pusht/PushT-v0"
NUM_EVAL_EPISODES = 100


class Logger:
    """记录训练和评估指标。"""

    CSV_DISALLOWED_TYPES = (wandb.Image, wandb.Video, wandb.Histogram)

    def __init__(self, path: Path):
        if path.exists():
            raise FileExistsError(f"日志目录 {path} 已存在。")
        path.mkdir(parents=True)
        self.path = path
        self.csv_path = path / "log.csv"
        self.header = None
        self.rows = []

    def log(self, row: dict[str, Any], step: int) -> None:
        row["step"] = step
        if self.header is None:
            self.header = [
                k
                for k, v in row.items()
                if not isinstance(v, self.CSV_DISALLOWED_TYPES)
            ]
            with self.csv_path.open("w") as f:
                f.write(",".join(self.header) + "\n")
        filtered_row = {
            k: v for k, v in row.items() if not isinstance(v, self.CSV_DISALLOWED_TYPES)
        }
        with self.csv_path.open("a") as f:
            f.write(
                ",".join([str(filtered_row.get(k, "")) for k in self.header]) + "\n"
            )
        wandb.log(row, step=step)
        self.rows.append(copy.deepcopy(row))

    def dump_for_grading(self) -> None:
        wandb_dir = Path(wandb.run.dir).parent
        wandb.finish()
        shutil.copytree(wandb_dir, self.path / "wandb")


def resize_frame(frame: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    image = Image.fromarray(frame)
    resized = image.resize(size, resample=Image.BILINEAR)
    return np.asarray(resized)


def encode_video(frames: list[np.ndarray], fps: int = 20) -> wandb.Video | None:
    if not frames:
        return None

    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
        tmp_path = tmp.name

    try:
        with imageio.get_writer(
            tmp_path,
            fps=fps,
            codec="libx264",
            macro_block_size=1,
        ) as writer:
            for frame in frames:
                writer.append_data(frame)
        with open(tmp_path, "rb") as f:
            video_bytes = f.read()
        return wandb.Video(io.BytesIO(video_bytes), format="mp4")
    finally:
        try:
            os.remove(tmp_path)
        except FileNotFoundError:
            pass


def log_checkpoint_artifact(model: BasePolicy, step: int) -> None:
    if wandb.run is None:
        raise RuntimeError("wandb.init 未能创建实验运行记录。")

    run_dir = Path(wandb.run.dir)
    checkpoint_dir = run_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = checkpoint_dir / f"checkpoint_step_{step}.pkl"
    torch.save(model, checkpoint_path)

    artifact = wandb.Artifact(
        name=f"policy-checkpoint-{wandb.run.id}",
        type="model",
        metadata={"step": step},
    )
    artifact.add_file(checkpoint_path.as_posix(), name=checkpoint_path.name)
    wandb.log_artifact(artifact)


def evaluate_policy(
    model: BasePolicy,
    normalizer: Normalizer,
    device: torch.device,
    chunk_size: int,
    video_size: tuple[int, int],
    num_video_episodes: int,
    flow_num_steps: int,
    step: int,
    logger: Logger,
) -> None:
    """在 Push-T 环境中评估策略，将结果记录到 Weights & Biases。

    使用给定策略运行固定数量的回合。每次调用策略前先将观测归一化，
    再由策略生成一个动作块。流匹配策略可以通过多步采样生成动作块。
    将动作反归一化后依次执行。若动作块用完而回合尚未结束，就重新采样。

    每个回合取一次最大奖励，再对所有回合取平均，记为 ``eval/mean_reward``。
    前 ``num_video_episodes`` 个回合还会录制视频。评估结束后，将策略保存为
    ``.pkl`` 文件，并以当前训练步数标记，作为 W&B 制品上传。

    参数
        model: 待评估的策略。
        normalizer: 对状态做归一化、对动作做反归一化的工具。
        device: 运行策略推理的设备。
        chunk_size: 每次调用策略生成的动作数。
        video_size: 渲染视频的尺寸，顺序为（宽，高）。
        num_video_episodes: 要录制视频的回合数。
        flow_num_steps: 流匹配策略的去噪步数。
        step: 写入日志和制品元数据的训练步数。
        logger: 记录评估指标的日志对象。
    """
    model.eval()
    rewards: list[float] = []
    videos: list[wandb.Video] = []

    env = gym.make(ENV_ID, obs_type="state", render_mode="rgb_array")
    action_low = env.action_space.low
    action_high = env.action_space.high

    for ep_idx in range(NUM_EVAL_EPISODES):
        obs, _ = env.reset(seed=ep_idx)
        done = False
        chunk_index = chunk_size
        action_chunk: np.ndarray | None = None
        frames: list[np.ndarray] = []
        max_reward = 0.0
        save_video = ep_idx < num_video_episodes

        while not done:
            if action_chunk is None or chunk_index >= chunk_size:
                state = (
                    torch.from_numpy(normalizer.normalize_state(obs)).float().to(device)
                )
                with torch.no_grad():
                    pred_chunk = (
                        model.sample_actions(
                            state.unsqueeze(0), num_steps=flow_num_steps
                        )
                        .cpu()
                        .numpy()[0]
                    )
                action_chunk = normalizer.denormalize_action(pred_chunk)
                action_chunk = np.clip(action_chunk, action_low, action_high)
                chunk_index = 0

            action = action_chunk[chunk_index]
            obs, reward, terminated, truncated, info = env.step(
                action.astype(np.float32)
            )
            if save_video:
                frame = env.render()
                frame = resize_frame(frame, video_size)
                frames.append(frame)
            max_reward = max(max_reward, float(reward))
            done = terminated or truncated
            chunk_index += 1

        rewards.append(max_reward)
        if save_video:
            video = encode_video(frames, fps=20)
            if video is not None:
                videos.append(video)

    env.close()
    log_data: dict[str, float | wandb.Video] = {
        "eval/mean_reward": float(np.mean(rewards))
    }
    for idx, video in enumerate(videos):
        log_data[f"eval/rollout_ep{idx}"] = video
    logger.log(log_data, step=step)
    log_checkpoint_artifact(model, step=step)
