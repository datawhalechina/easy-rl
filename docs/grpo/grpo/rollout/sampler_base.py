from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List

import torch


@dataclass
class RolloutOutput:
    # 将提示和组内回答两个维度展平，共 batch_size * group_size 条回答。
    prompt_messages: List[List[Dict[str, str]]]
    completion_texts: List[str]

    # 模型执行 PPO 式更新所需的张量
    input_ids: torch.Tensor       # [N, L]
    attention_mask: torch.Tensor  # [N, L]
    completion_mask: torch.Tensor # [N, L-1] 浮点掩码，取值为 0 或 1
    old_logprobs: torch.Tensor    # [N, L-1]
    ref_logprobs: torch.Tensor    # [N, L-1]

    # 元数据
    prompt_input_len: int         # 调用 generate 时使用的提示长度，含填充位置
    group_size: int
    task_names: List[str]         # [N] 每条回答所属的任务名称
    task_metas: List[Dict[str, Any]]  # [N] 每条回答的元数据，包含标准答案等信息


class Sampler:
    def rollout(self, *args, **kwargs) -> RolloutOutput:
        raise NotImplementedError
