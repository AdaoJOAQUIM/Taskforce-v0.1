"""
QLoRA CPU Training Pipeline
============================
Fine-tune large language models on CPU using QLoRA
(Quantized Low-Rank Adaptation).

CPU-specific optimizations:
  - Load model in 8-bit/4-bit INT quantization
  - LoRA rank r=8 for minimal parameter count
  - Gradient checkpointing to reduce memory
  - Small batch size + gradient accumulation
  - BFloat16 disabled (use FP32 on CPU)

References:
  - "QLoRA: Efficient Finetuning of Quantized LLMs"
    Dettmers et al. 2023, https://arxiv.org/abs/2305.14314
  - PEFT library: https://github.com/huggingface/peft
  - HuggingFace TRL: https://github.com/huggingface/trl
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from loguru import logger


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="QLoRA CPU fine-tuning")
    p.add_argument("--model", default="microsoft/phi-2", help="Base model HF ID")
    p.add_argument("--dataset", required=True, help="JSONL dataset path")
    p.add_argument("--output", default="outputs/qlora-finetuned", help="Output directory")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--max-length", type=int, default=512)
    p.add_argument("--lora-r", type=int, default=8)
    p.add_argument("--lora-alpha", type=int, default=16)
    p.add_argument("--lora-dropout", type=float, default=0.1)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--cpu-only", action="store_true", default=True)
    p.add_argument("--max-steps", type=int, default=-1)
    return p.parse_args()


def load_dataset_jsonl(path: str) -> list[dict]:
    data = []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    logger.info(f"Loaded {len(data)} samples from {path}")
    return data


def format_prompt(sample: dict) -> str:
    """Format a dataset sample as an instruction-following prompt."""
    if "instruction" in sample and "output" in sample:
        inp = sample.get("input", "")
        if inp:
            return f"### Instruction:\n{sample['instruction']}\n\n### Input:\n{inp}\n\n### Response:\n{sample['output']}"
        return f"### Instruction:\n{sample['instruction']}\n\n### Response:\n{sample['output']}"
    if "text" in sample:
        return sample["text"]
    if "prompt" in sample and "completion" in sample:
        return f"{sample['prompt']}{sample['completion']}"
    return str(sample)


def train(args: argparse.Namespace) -> None:
    try:
        import torch
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            TrainingArguments,
            Trainer,
            DataCollatorForLanguageModeling,
        )
        from peft import LoraConfig, get_peft_model, TaskType, prepare_model_for_kbit_training
        from datasets import Dataset
    except ImportError as e:
        logger.error(f"Missing dependency: {e}. Run: pip install transformers peft datasets")
        return

    logger.info(f"QLoRA CPU training: {args.model} → {args.output}")
    t0 = time.perf_counter()

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load base model (FP32 on CPU, or INT8 if bitsandbytes available)
    model_kwargs: dict = {
        "device_map": "cpu",
        "trust_remote_code": True,
        "torch_dtype": torch.float32,
    }
    try:
        import bitsandbytes
        from transformers import BitsAndBytesConfig
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_8bit=True,
            llm_int8_skip_modules=["lm_head"],
        )
        logger.info("Using INT8 quantization via bitsandbytes")
    except ImportError:
        logger.info("bitsandbytes not available, using FP32")

    model = AutoModelForCausalLM.from_pretrained(args.model, **model_kwargs)
    model.gradient_checkpointing_enable()

    # LoRA configuration
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
        bias="none",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # Prepare dataset
    raw_data = load_dataset_jsonl(args.dataset)
    texts = [format_prompt(s) for s in raw_data]

    def tokenize(texts: list[str]) -> dict:
        return tokenizer(
            texts,
            truncation=True,
            max_length=args.max_length,
            padding="max_length",
            return_tensors="pt",
        )

    tokenized = tokenize(texts)
    dataset = Dataset.from_dict({
        "input_ids": tokenized["input_ids"].tolist(),
        "attention_mask": tokenized["attention_mask"].tolist(),
        "labels": tokenized["input_ids"].tolist(),
    })

    # Training arguments (CPU-optimized)
    training_args = TrainingArguments(
        output_dir=args.output,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        fp16=False,        # Disabled on CPU
        bf16=False,        # Disabled on CPU
        optim="adamw_torch",
        logging_steps=10,
        save_steps=100,
        save_total_limit=2,
        dataloader_num_workers=0,
        no_cuda=True,      # Force CPU
        max_steps=args.max_steps if args.max_steps > 0 else -1,
        report_to="none",
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False),
    )

    trainer.train()
    elapsed = time.perf_counter() - t0

    # Save
    os.makedirs(args.output, exist_ok=True)
    trainer.save_model(args.output)
    tokenizer.save_pretrained(args.output)
    logger.info(f"Training complete in {elapsed/60:.1f} min. Saved to {args.output}")


if __name__ == "__main__":
    train(parse_args())
