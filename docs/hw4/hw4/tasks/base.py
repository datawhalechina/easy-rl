from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class TaskExample:
    # 任务定义的元数据，包括标准答案、数值等。
    meta: Dict[str, Any]

    # 输入模型的对话消息
    messages: List[Dict[str, str]]

    # 便于阅读的任务名称
    task_name: str


class Task:
    name: str = "base"

    def sample_train_batch(self, batch_size: int) -> List[TaskExample]:
        raise NotImplementedError

    def reward(self, example: TaskExample, completion_text: str) -> Tuple[float, Dict[str, Any]]:
        """返回奖励及附加信息 (reward, info)。"""
        raise NotImplementedError

    def evaluate(self, *args, **kwargs) -> Dict[str, float]:
        """返回各项评估指标组成的字典。"""
        raise NotImplementedError
