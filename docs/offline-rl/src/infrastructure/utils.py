from collections import OrderedDict
import numpy as np
import copy
from networks.rl_networks import Policy
import gymnasium
import cv2
import time
import re
from infrastructure import pytorch_util as ptu
from typing import Dict, Tuple, List


class EpisodeMonitor(gymnasium.Wrapper):
    """用于统计每个回合运行情况的环境包装器。"""

    def __init__(self, env, filter_regexes=None):
        super().__init__(env)
        self._reset_stats()
        self.total_timesteps = 0
        self.filter_regexes = filter_regexes if filter_regexes is not None else []

    def _reset_stats(self):
        self.reward_sum = 0.0
        self.episode_length = 0
        self.start_time = time.time()

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)

        # 删除不需要写入日志的键。
        for filter_regex in self.filter_regexes:
            for key in list(info.keys()):
                if re.match(filter_regex, key) is not None:
                    del info[key]

        self.reward_sum += reward
        self.episode_length += 1
        self.total_timesteps += 1
        info['total'] = {'timesteps': self.total_timesteps}

        if terminated or truncated:
            info['episode'] = {}
            info['episode']['final_reward'] = reward
            info['episode']['return'] = self.reward_sum
            info['episode']['length'] = self.episode_length
            info['episode']['duration'] = time.time() - self.start_time

            if hasattr(self.unwrapped, 'get_normalized_score'):
                info['episode']['normalized_return'] = (
                    self.unwrapped.get_normalized_score(info['episode']['return']) * 100.0
                )

        return observation, reward, terminated, truncated, info

    def reset(self, *args, **kwargs):
        self._reset_stats()
        return self.env.reset(*args, **kwargs)


def sample_trajectory(
    env: gymnasium.Env, policy: Policy, max_length: int, render: bool = False
) -> Dict[str, np.ndarray]:
    """用给定策略在环境中采样一条轨迹。"""
    ob, info = env.reset()
    obs, acs, rewards, next_obs, terminals, image_obs = [], [], [], [], [], []
    steps = 0

    while True:
        # 渲染当前画面。
        if render:
            img = env.render().copy()
            image_obs.append(
                cv2.resize(img, dsize=(250, 250), interpolation=cv2.INTER_CUBIC)
            )

        ac = policy.get_action(ob)
        next_ob, rew, terminated, truncated, info = env.step(ac)
        done = terminated or truncated
        steps += 1
        rollout_done = done or steps > max_length

        # 记录执行动作后的结果。
        obs.append(ob)
        acs.append(ac)
        rewards.append(rew)
        next_obs.append(next_ob)
        terminals.append(rollout_done)

        ob = next_ob  # 进入下一个时间步。

        # 回合结束时停止采样。
        if rollout_done:
            break

    episode_statistics = {"l": steps, "r": np.sum(rewards), "s": info["success"]}
    if "episode" in info:
        episode_statistics.update(info["episode"])

    env.close()

    return {
        "observation": np.array(obs, dtype=np.float32),
        "image_obs": np.array(image_obs, dtype=np.uint8),
        "reward": np.array(rewards, dtype=np.float32),
        "action": np.array(acs, dtype=np.float32),
        "next_observation": np.array(next_obs, dtype=np.float32),
        "terminal": np.array(terminals, dtype=np.float32),
        "episode_statistics": episode_statistics,
    }


def sample_trajectories(
    env: gymnasium.Env,
    policy: Policy,
    min_timesteps_per_batch: int,
    max_length: int,
    render: bool = False,
) -> Tuple[List[Dict[str, np.ndarray]], int]:
    """持续用策略采样轨迹，直到累计步数达到或超过 min_timesteps_per_batch。"""
    timesteps_this_batch = 0
    trajs = []
    while timesteps_this_batch < min_timesteps_per_batch:
        # 采样一条轨迹。
        traj = sample_trajectory(env, policy, max_length, render)
        trajs.append(traj)

        # 累加已采集的时间步数。
        timesteps_this_batch += len(traj["reward"])
    return trajs, timesteps_this_batch


def sample_n_trajectories(
    env: gymnasium.Env, policy: Policy, ntraj: int, max_length: int, render: bool = False
):
    """采集 ntraj 条轨迹。"""
    trajs = []
    for _ in range(ntraj):
        # 采样一条轨迹。
        traj = sample_trajectory(env, policy, max_length, render)
        trajs.append(traj)
    return trajs
