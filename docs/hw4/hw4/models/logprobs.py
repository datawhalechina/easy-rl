from __future__ import annotations

from typing import Tuple

import torch
import torch.nn.functional as F


def compute_per_token_logprobs(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    *,
    enable_grad: bool = True,
) -> torch.Tensor:
    """返回 t = 1, …, L-1 的 log p(x_t | x_<t)。input_ids 和 attention_mask 的形状均为 [B, L]，输出形状为 [B, L-1]。"""
    # TODO(student): 计算下一个词元的对数概率，并与目标词元对齐。
    #
    # B 表示批次大小，即序列数。
    # L 表示分词后的序列长度，包含提示、回答和填充位置。
    # V 表示词表大小。
    #
    # 按下面的方式调用 Hugging Face 模型。
    #     out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    # 此时 out.logits 的形状为 [B, L, V]。
    #
    # 对位置 t >= 1 的目标词元 x_t，要用前一个位置 t-1 的 logits 评分。
    #     log p(x_t | x_<t) = log_softmax(logits[:, t-1, :])[x_t]
    #
    # 直接做法是取出形状为 [B, L-1, V] 的 logits[:, :-1, :]，再计算
    # 同样大小的稠密 log_softmax 张量，最后按 input_ids[:, 1:] 取出各目标词元的值。
    #
    # 为了节省显存，可以复用已有的 logits，调用 F.cross_entropy(..., reduction='none')。
    # 交叉熵将 log_softmax、取出目标词元对应的值和取负号这三步合在了一起。
    #
    # 1. 取 logits[:, :-1, :]，形状为 [B, L-1, V]。
    # 2. 取 targets = input_ids[:, 1:]，形状为 [B, L-1]。
    # 3. 分别展平为 [B*(L-1), V] 和 [B*(L-1)]。
    # 4. 用 reduction='none' 计算每个词元的负对数似然（NLL）。
    # 5. 取负号，再将形状还原为 [B, L-1]。
    #
    # 注意 enable_grad 的取值。设为 False 时，不应构建自动求导计算图。
    raise NotImplementedError("TODO: 请实现 compute_per_token_logprobs，计算逐词元对数概率。")


def build_completion_mask(
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    prompt_input_len: int,
    pad_token_id: int,
) -> torch.Tensor:
    """构造形状为 [B, L-1] 的逐词元掩码，只选中生成的回答词元。"""
    # TODO(student): 返回形状为 [B, L-1] 的浮点掩码，与 input_ids 位于同一设备。
    # input_ids 和 attention_mask 的形状均为 [B, L]。
    #
    # 逐词元对数概率张量的列索引 t 从 0 到 L-2，第 t 列对应 input_ids[:, t+1]。
    # 仅当位置 t+1 属于生成的回答且不是填充位置时，mask[:, t] 才取 1，其余位置取 0。
    #
    # 在追加回答之前，填充后的提示长度为 prompt_input_len。
    # 因此，第一个回答词元在 input_ids 中的索引为 prompt_input_len，
    # 在对数概率张量中的索引为 prompt_input_len - 1。
    #
    # 可以直接用 attention_mask 排除填充位置。函数也提供了 pad_token_id，按需使用即可。
    raise NotImplementedError("TODO: 请实现 build_completion_mask，生成回答词元掩码。")


def masked_sum(x: torch.Tensor, mask: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return (x * mask).sum(dim=1) / (mask.sum(dim=1) + eps)


def masked_mean(x: torch.Tensor, mask: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return (x * mask).sum() / (mask.sum() + eps)


def masked_mean_per_row(x: torch.Tensor, mask: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return (x * mask).sum(dim=1) / (mask.sum(dim=1) + eps)


def approx_kl_from_logprobs(
    new_logprobs: torch.Tensor,
    ref_logprobs: torch.Tensor,
    mask: torch.Tensor,
    eps: float = 1e-8,
    log_ratio_clip: float = 20.0,
) -> torch.Tensor:
    """用采样得到的动作构造非负的 KL 散度估计量。"""
    # TODO(student): 对 KL 散度估计量求掩码均值。三个输入的形状均为 [B, L-1]，
    # mask 只选中回答词元。
    #
    # 这里只对采样得到的回答词元 a 计算估计值并取平均。逐位置遍历整个词表
    # 才能计算精确的 KL 散度，本题采用采样近似。
    #
    # 1. delta = clamp(log p_ref(a) - log p_new(a), [-log_ratio_clip, log_ratio_clip])
    # 2. per_token = exp(delta) - delta - 1
    # 3. 返回回答词元上 per_token 的掩码均值。
    #
    # 为什么可以这样估计 KL(p_new || p_ref)？
    # 先考虑未裁剪的 delta = log(p_ref(a) / p_new(a))。当 a ~ p_new 时，
    #     E[exp(delta)] = E[p_ref(a) / p_new(a)] = 1。
    # 因此
    #     E[exp(delta) - delta - 1] = -E[delta]
    #                               = E[log p_new(a) - log p_ref(a)]
    #                               = KL(p_new || p_ref)。
    #
    # 默认将 delta 裁剪到 [-20, 20]，以提高数值稳定性并控制方差。
    raise NotImplementedError("TODO: 请实现 approx_kl_from_logprobs，估计 KL 散度。")
