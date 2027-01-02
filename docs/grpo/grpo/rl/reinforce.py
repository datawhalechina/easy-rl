from __future__ import annotations

import math
from typing import Dict

import torch

from grpo.models.logprobs import (
    approx_kl_from_logprobs,
    compute_per_token_logprobs,
    masked_mean,
    masked_mean_per_row,
)
from grpo.rl.base import RLAlgorithm
from grpo.rollout.rollout_buffer import RolloutBatch, iter_minibatches
from grpo.utils.torch_utils import clip_grad_norm_


class Reinforce(RLAlgorithm):
    """使用组内归一化优势，只用每条样本做一遍同策略 REINFORCE 更新。"""

    name = "reinforce"

    def update(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        rollout: RolloutBatch,
        grad_accum_steps: int = 1,
    ) -> Dict[str, float]:
        cfg = self.cfg
        model.train()
        model.config.use_cache = False

        total_loss = 0.0
        total_kl = 0.0
        total_entropy = 0.0
        n_mb = 0
        accum = 0
        skipped_empty = 0
        skipped_nonfinite = 0
        total_grad_norm = 0.0
        opt_steps = 0
        trainable_params = [p for p in model.parameters() if p.requires_grad]

        optimizer.zero_grad(set_to_none=True)
        rng = torch.Generator(device=rollout.input_ids.device)
        rng.manual_seed(self._next_update_seed())

        for mb in iter_minibatches(
            rollout,
            cfg.minibatch_size,
            shuffle=True,
            generator=rng,
            device=next(model.parameters()).device,
        ):
            adv = mb.advantages.clamp(-cfg.adv_clip, cfg.adv_clip).detach()
            mask = mb.completion_mask
            if float(mask.sum().item()) <= 0.0:
                skipped_empty += 1
                continue

            # TODO(student): 计算下方损失函数和日志记录需要的 REINFORCE 小批量统计量。
            #
            # 各张量的形状如下。
            # - mb.input_ids、mb.attention_mask 为 [B_mb, L]。
            # - new_logp、mb.ref_logprobs、mask 为 [B_mb, L-1]。
            # - adv 为 [B_mb]，每条回答对应一个优势值。
            #
            # 采样时已缓存冻结参考策略的 mb.ref_logprobs。这里的 REINFORCE
            # 不使用 mb.old_logprobs，只需用当前可训练的策略重新计算 new_logp。
            #
            # 这份同策略 REINFORCE 实现只遍历一遍采样数据，没有 ppo_epochs 循环。
            # 仍然要留意 minibatch_size 和 grad_accum_steps。一个采样批次可能会拆成
            # 多个小批量，分多次累积梯度或执行多次优化器更新。
            #
            # 建议按以下顺序计算。
            # 1. new_logp = compute_per_token_logprobs(model, mb.input_ids, mb.attention_mask)
            # 2. 在每条回答内部，对有效回答词元的对数概率求平均。
            #      seq_logp_i = sum_t mask_{i,t} * logp_{i,t} / (sum_t mask_{i,t} + eps)
            #    可直接使用上面导入的 masked_mean_per_row(...)。
            # 3. 构造序列级的 REINFORCE 目标。
            #      pg_loss = - mean_i (A_i * seq_logp_i)
            # 4. kl = approx_kl_from_logprobs(new_logp, mb.ref_logprobs, mask)
            # 5. entropy = -masked_mean(new_logp, mask)
            #    该值只用于日志，损失中不要加入熵项。
            raise NotImplementedError("TODO: 请补全 Reinforce.update 中的小批量计算。")

            loss = (pg_loss + cfg.kl_coef * kl) / max(1, grad_accum_steps)
            if not torch.isfinite(loss):
                skipped_nonfinite += 1
                optimizer.zero_grad(set_to_none=True)
                accum = 0
                continue
            loss.backward()

            accum += 1

            if (accum % max(1, grad_accum_steps)) == 0:
                gnorm = clip_grad_norm_(trainable_params, cfg.max_grad_norm)
                if not math.isfinite(gnorm):
                    skipped_nonfinite += 1
                    optimizer.zero_grad(set_to_none=True)
                    accum = 0
                    continue
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                total_grad_norm += float(gnorm)
                opt_steps += 1

            total_loss += float((loss.detach() * max(1, grad_accum_steps)).item())
            total_kl += float(kl.detach().item())
            total_entropy += float(entropy.detach().item())
            n_mb += 1

        if accum > 0 and (accum % max(1, grad_accum_steps)) != 0:
            gnorm = clip_grad_norm_(trainable_params, cfg.max_grad_norm)
            if math.isfinite(gnorm):
                optimizer.step()
                total_grad_norm += float(gnorm)
                opt_steps += 1
            else:
                skipped_nonfinite += 1
            optimizer.zero_grad(set_to_none=True)

        denom = max(1, n_mb)
        return {
            "train/policy_loss_with_kl_penalty_mean_over_minibatches": total_loss / denom,
            "train/approximate_kl_divergence_policy_vs_reference_mean_over_minibatches": total_kl / denom,
            "train/policy_token_entropy_mean_over_minibatches": total_entropy / denom,
            "train/count_minibatches_skipped_because_completion_mask_had_no_tokens": float(skipped_empty),
            "train/count_update_attempts_skipped_due_to_nonfinite_loss_or_gradients": float(skipped_nonfinite),
            "train/gradient_global_norm_after_clipping_mean_over_optimizer_steps": total_grad_norm / max(1, opt_steps),
            "train/count_optimizer_steps_per_training_iteration": float(opt_steps),
        }
