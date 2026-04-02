"""
DeepSpeed CPU Training Pipeline
================================
Distributed CPU training using DeepSpeed ZeRO Stage 1/2
with CPU offloading for optimizer states.

CPU-specific optimizations:
  - ZeRO Stage 1: optimizer state partitioning
  - CPU Adam optimizer (more efficient than CUDA Adam on CPU)
  - Gradient checkpointing
  - FP32 accumulation

References:
  - DeepSpeed: https://github.com/microsoft/DeepSpeed
  - ZeRO: Rajbhandari et al. 2020, https://arxiv.org/abs/1910.02054
  - DeepSpeed CPU Adam: https://www.deepspeed.ai/docs/config-json/#optimizer-parameters
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


DS_CPU_STAGE1_CONFIG = {
    "train_micro_batch_size_per_gpu": 1,
    "gradient_accumulation_steps": 16,
    "optimizer": {
        "type": "Adam",
        "params": {
            "lr": 1e-4,
            "betas": [0.9, 0.999],
            "eps": 1e-8,
            "weight_decay": 0.01,
        },
    },
    "scheduler": {
        "type": "WarmupLR",
        "params": {
            "warmup_min_lr": 0,
            "warmup_max_lr": 1e-4,
            "warmup_num_steps": 100,
        },
    },
    "zero_optimization": {
        "stage": 1,
        "reduce_bucket_size": 5e7,
    },
    "fp16": {"enabled": False},
    "bf16": {"enabled": False},
    "gradient_clipping": 1.0,
    "steps_per_print": 50,
    "wall_clock_breakdown": False,
    "csv_monitor": {
        "enabled": True,
        "output_path": "outputs/deepspeed_metrics/",
        "job_name": "taskforce-cpu-training",
    },
}

DS_CPU_STAGE2_CONFIG = {
    **DS_CPU_STAGE1_CONFIG,
    "zero_optimization": {
        "stage": 2,
        "offload_optimizer": {
            "device": "cpu",
            "pin_memory": True,
        },
        "allgather_partitions": True,
        "reduce_scatter": True,
        "overlap_comm": False,
        "contiguous_gradients": True,
    },
}


def save_config(config: dict, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(config, f, indent=2)


def main():
    parser = argparse.ArgumentParser(description="DeepSpeed CPU training")
    parser.add_argument("--model", default="microsoft/phi-2")
    parser.add_argument("--dataset", default="data/train.jsonl")
    parser.add_argument("--output", default="outputs/deepspeed-trained")
    parser.add_argument("--config", default="training/deepspeed_cpu/configs/ds_cpu_stage1.json")
    parser.add_argument("--stage", type=int, choices=[1, 2], default=1)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=1)
    args = parser.parse_args()

    # Save configs
    os.makedirs("training/deepspeed_cpu/configs", exist_ok=True)
    save_config(DS_CPU_STAGE1_CONFIG, "training/deepspeed_cpu/configs/ds_cpu_stage1.json")
    save_config(DS_CPU_STAGE2_CONFIG, "training/deepspeed_cpu/configs/ds_cpu_stage2.json")

    try:
        import deepspeed
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError:
        print("DeepSpeed not installed. Run: pip install deepspeed")
        return

    ds_config = DS_CPU_STAGE1_CONFIG if args.stage == 1 else DS_CPU_STAGE2_CONFIG

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.float32, device_map="cpu"
    )

    engine, optimizer, _, scheduler = deepspeed.initialize(
        model=model,
        config=ds_config,
    )

    print(f"DeepSpeed ZeRO Stage {args.stage} initialized on CPU")
    print(f"Model: {args.model}")
    print(f"Output: {args.output}")
    print("Note: For full training, integrate with dataset loader and training loop.")


if __name__ == "__main__":
    main()
