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


class GRPO(RLAlgorithm):
    """在回答词元上使用 PPO 式裁剪替代目标，执行 GRPO 更新。"""

    name = "grpo"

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
        total_clipfrac = 0.0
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

        for _ in range(cfg.ppo_epochs):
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

                # TODO(student): 计算下方损失函数和日志记录需要的 GRPO 小批量统计量。
                #
                # 各张量的形状如下。
                # - mb.input_ids、mb.attention_mask 为 [B_mb, L]。
                # - new_logp、mb.old_logprobs、mb.ref_logprobs、mask 为 [B_mb, L-1]。
                # - adv 为 [B_mb]，每条回答对应一个优势值。
                #
                # 采样时已经缓存了以下两个张量。
                # - mb.old_logprobs 记录行为策略对采样词元给出的对数概率。
                # - mb.ref_logprobs 记录冻结的参考策略对这些词元给出的对数概率。
                # 本次更新只需要用当前可训练的策略重新计算 new_logp。
                #
                # 建议按以下顺序计算。
                # 1. new_logp = compute_per_token_logprobs(model, mb.input_ids, mb.attention_mask)
                # 2. 先裁剪再取指数，以保证数值稳定。
                #    log_ratio = clamp(new_logp - mb.old_logprobs, [-20, 20])
                # 3. ratio = exp(log_ratio)
                # 4. 通过 adv.unsqueeze(1) 把每条回答的优势广播到各个词元。
                # 5. 分别构造裁剪前后的逐词元目标，再按 PPO 的做法取较小值。
                #      unclipped_t = ratio_t * A_i
                #      clipped_t   = clip(ratio_t, 1-clip_eps, 1+clip_eps) * A_i
                #      per_token_obj_t = min(unclipped_t, clipped_t) * mask_t
                # 6. 用 mask 将提示和填充位置置零，再在每条回答内部对有效词元求平均。
                #      seq_obj_i = sum_t per_token_obj_{i,t} / (sum_t mask_{i,t} + eps)
                #    可直接使用上面导入的 masked_mean_per_row(...)。
                # 7. pg_loss = - mean_i seq_obj_i
                # 8. kl = approx_kl_from_logprobs(new_logp, mb.ref_logprobs, mask)
                # 9. entropy = -masked_mean(new_logp, mask)
                #    该值只用于日志，损失中不要加入熵项。
                # 10. 计算 clipfrac，即所有有效回答词元中，概率比落在
                #     [1-clip_eps, 1+clip_eps] 之外而被裁剪的比例。
                raise NotImplementedError("TODO: 请补全 GRPO.update 中的小批量计算。")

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
                total_clipfrac += float(clipfrac.detach().item())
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
            "train/fraction_of_completion_tokens_where_ppo_ratio_was_clipped_mean_over_minibatches": total_clipfrac / denom,
            "train/count_minibatches_skipped_because_completion_mask_had_no_tokens": float(skipped_empty),
            "train/count_update_attempts_skipped_due_to_nonfinite_loss_or_gradients": float(skipped_nonfinite),
            "train/gradient_global_norm_after_clipping_mean_over_optimizer_steps": total_grad_norm / max(1, opt_steps),
            "train/count_optimizer_steps_per_training_iteration": float(opt_steps),
        }
