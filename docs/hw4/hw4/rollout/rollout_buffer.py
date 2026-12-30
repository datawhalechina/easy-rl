from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterator, Optional, Tuple

import torch


@dataclass
class RolloutBatch:
    input_ids: torch.Tensor          # [N, L]
    attention_mask: torch.Tensor     # [N, L]
    completion_mask: torch.Tensor    # [N, L-1] 浮点型
    old_logprobs: torch.Tensor       # [N, L-1]
    ref_logprobs: torch.Tensor       # [N, L-1]
    rewards: torch.Tensor            # [N]
    advantages: torch.Tensor         # [N]

    # 可选的调试信息
    task_names: Optional[list] = None
    completion_texts: Optional[list] = None

    def to(self, device: torch.device) -> "RolloutBatch":
        return RolloutBatch(
            input_ids=self.input_ids.to(device, non_blocking=True),
            attention_mask=self.attention_mask.to(device, non_blocking=True),
            completion_mask=self.completion_mask.to(device, non_blocking=True),
            old_logprobs=self.old_logprobs.to(device, non_blocking=True),
            ref_logprobs=self.ref_logprobs.to(device, non_blocking=True),
            rewards=self.rewards.to(device, non_blocking=True),
            advantages=self.advantages.to(device, non_blocking=True),
            task_names=self.task_names,
            completion_texts=self.completion_texts,
        )


def iter_minibatches(
    batch: RolloutBatch,
    minibatch_size: int,
    shuffle: bool = True,
    generator: Optional[torch.Generator] = None,
    device: Optional[torch.device] = None,
) -> Iterator[RolloutBatch]:
    # TODO(student): 每次生成一个大小为 minibatch_size 的 RolloutBatch 小批量。
    #
    # - N = batch.input_ids.shape[0] 表示采样得到的回答总数。
    # - 当 shuffle=True 时，使用传入的 generator 调用 torch.randperm 打乱索引。
    # - 否则按原顺序 0, 1, ..., N-1 遍历。
    # - 所有张量字段必须用同一组小批量索引切片。
    # - 如果包含 task_names 和 completion_texts，也要按相同的索引取值，保证一一对应。
    # - 若 device 不为 None，在 yield 之前将小批量移到该设备。
    raise NotImplementedError("TODO: 请实现 iter_minibatches，按小批量返回采样数据。")
