from __future__ import annotations
from dataclasses import dataclass

@dataclass
class TrainConfig:
    model_name: str = "Qwen/Qwen2.5-Math-1.5B-Instruct"
    output_dir: str = "runs/default"
    task: str = "format_copy"  # format_copy（格式化复制）或 math_hard（高难度数学题）

    seed: int = 0
    steps: int = 1200

    batch_size: int = 8
    group_size: int = 6

    # 采样设置
    min_new_tokens: int = 1
    max_new_tokens: int = 512
    max_prompt_tokens: int = 512
    temperature: float = 0.8
    top_p: float = 0.95
    top_k: int = 0
    repetition_penalty: float = 1.0

    # 仅更新 LoRA 参数，保持基础模型冻结。
    lr: float = 3e-5
    weight_decay: float = 0.0
    betas1: float = 0.9
    betas2: float = 0.95
    warmup_steps: int = 100
    grad_accum_steps: int = 1

    # 强化学习更新的超参数
    algo: str = "grpo"      # reinforce（单遍更新）或 grpo（可多轮复用样本）
    ppo_epochs: int = 1  # GRPO 的更新轮数。使用 REINFORCE 时必须设为 1。
    minibatch_size: int = 8
    clip_eps: float = 0.1
    kl_coef: float = 0.05
    max_grad_norm: float = 0.5
    adv_clip: float = 5.0
    normalize_advantages: bool = False

    # LoRA 适配器配置
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: str = "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj"
    lora_bias: str = "none"

    # 显存与运行速度
    grad_checkpointing: bool = True
    rollout_on_cpu: bool = True # 在 GPU 上采样，结果暂存到 CPU，等到需要时再调回，以节省显存。
    cuda_empty_cache_interval: int = 0

    # 日志与检查点
    wandb_project: str = "llm-rl-hw4"
    wandb_name: str = "run"
    wandb_enabled: bool = True
    sample_log_interval: int = 10
    sample_markdown_log_interval: int = 1
    sample_log_n: int = 3
    sample_log_max_chars: int = 3000

    eval_interval: int = 100
    save_interval: int = 100

    # 评估样本数上限
    format_copy_eval_n: int = 64
    math_hard_eval_n: int = 512
    eval_batch_size: int = 32
