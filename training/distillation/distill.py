"""
Knowledge Distillation Pipeline (CPU)
======================================
Train small student models from large teacher models on CPU.

Techniques:
  - Response distillation (soft labels / KL divergence)
  - Intermediate layer distillation
  - Task-specific distillation with CPU-friendly student architectures

References:
  - "Distilling the Knowledge in a Neural Network": Hinton et al. 2015
    https://arxiv.org/abs/1503.02531
  - "DistilBERT": Sanh et al. 2019, https://arxiv.org/abs/1910.01108
  - "TinyBERT": Jiao et al. 2020, https://arxiv.org/abs/1909.10351
"""

from __future__ import annotations

import argparse
import os

from loguru import logger


def distillation_loss(student_logits, teacher_logits, labels, temperature: float = 4.0, alpha: float = 0.5):
    """
    Combined distillation + task loss.
    L = alpha * L_distill + (1-alpha) * L_task
    """
    import torch
    import torch.nn.functional as F

    # Soft label loss (KL divergence with temperature)
    soft_student = F.log_softmax(student_logits / temperature, dim=-1)
    soft_teacher = F.softmax(teacher_logits / temperature, dim=-1)
    distill_loss = F.kl_div(soft_student, soft_teacher, reduction="batchmean") * (temperature ** 2)

    # Hard label loss
    task_loss = F.cross_entropy(student_logits, labels, ignore_index=-100)

    return alpha * distill_loss + (1 - alpha) * task_loss


def train_distillation(
    teacher_model_id: str,
    student_model_id: str,
    dataset_path: str,
    output_dir: str,
    temperature: float = 4.0,
    alpha: float = 0.5,
    epochs: int = 3,
    batch_size: int = 4,
    max_length: int = 256,
) -> None:
    """Full distillation training loop on CPU."""
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, get_scheduler
        from torch.optim import AdamW
        from torch.utils.data import DataLoader, Dataset as TorchDataset
        import json
    except ImportError as e:
        logger.error(f"Missing dep: {e}")
        return

    logger.info(f"Distillation: {teacher_model_id} → {student_model_id}")

    # Load models (CPU)
    tokenizer = AutoTokenizer.from_pretrained(teacher_model_id)
    teacher = AutoModelForCausalLM.from_pretrained(
        teacher_model_id, device_map="cpu", torch_dtype=torch.float32
    )
    student = AutoModelForCausalLM.from_pretrained(
        student_model_id, device_map="cpu", torch_dtype=torch.float32
    )
    teacher.eval()
    student.train()

    # Freeze teacher
    for p in teacher.parameters():
        p.requires_grad = False

    # Load dataset
    with open(dataset_path) as f:
        raw = [json.loads(l) for l in f if l.strip()]

    class SimpleDataset(TorchDataset):
        def __init__(self, data, tokenizer, max_len):
            self.data = data
            self.tok = tokenizer
            self.max_len = max_len

        def __len__(self):
            return len(self.data)

        def __getitem__(self, i):
            text = self.data[i].get("text", str(self.data[i]))
            enc = self.tok(text, truncation=True, max_length=self.max_len,
                          padding="max_length", return_tensors="pt")
            return {k: v.squeeze(0) for k, v in enc.items()}

    dataset = SimpleDataset(raw, tokenizer, max_length)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    optimizer = AdamW(student.parameters(), lr=2e-5)
    scheduler = get_scheduler("cosine", optimizer, num_warmup_steps=50,
                               num_training_steps=len(loader) * epochs)

    os.makedirs(output_dir, exist_ok=True)
    global_step = 0

    for epoch in range(epochs):
        total_loss = 0.0
        for batch in loader:
            input_ids = batch["input_ids"]
            attention_mask = batch["attention_mask"]
            labels = input_ids.clone()
            labels[attention_mask == 0] = -100

            with torch.no_grad():
                teacher_out = teacher(input_ids=input_ids, attention_mask=attention_mask)

            student_out = student(input_ids=input_ids, attention_mask=attention_mask)

            loss = distillation_loss(
                student_out.logits.view(-1, student_out.logits.size(-1)),
                teacher_out.logits.view(-1, teacher_out.logits.size(-1)),
                labels.view(-1),
                temperature=temperature,
                alpha=alpha,
            )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

            total_loss += loss.item()
            global_step += 1

            if global_step % 50 == 0:
                logger.info(f"Epoch {epoch+1} step {global_step}: loss={loss.item():.4f}")

        avg_loss = total_loss / len(loader)
        logger.info(f"Epoch {epoch+1}/{epochs}: avg_loss={avg_loss:.4f}")

    student.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    logger.info(f"Distillation complete. Student saved to {output_dir}")


def main():
    p = argparse.ArgumentParser(description="Knowledge Distillation (CPU)")
    p.add_argument("--teacher", required=True)
    p.add_argument("--student", required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--output", default="outputs/distilled-student")
    p.add_argument("--temperature", type=float, default=4.0)
    p.add_argument("--alpha", type=float, default=0.5)
    p.add_argument("--epochs", type=int, default=3)
    args = p.parse_args()
    train_distillation(
        args.teacher, args.student, args.dataset, args.output,
        temperature=args.temperature, alpha=args.alpha, epochs=args.epochs,
    )


if __name__ == "__main__":
    main()
