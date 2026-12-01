#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import logging
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from torch.utils.data import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    Trainer,
    TrainingArguments,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from rankiit_math.data import make_messages, read_jsonl, validate_train_valid  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
LOGGER = logging.getLogger("rankiit-qlora")
DEFAULT_BASE = "himanshunakrani9/TinyMathReason-1B-sft"


class TokenizedMathDataset(Dataset):
    def __init__(self, rows, tokenizer, max_length: int):
        self.items: list[dict[str, list[int]]] = []
        skipped_long = 0
        for row in rows:
            messages = make_messages(row)
            prompt_messages = messages[:-1]
            prompt_ids = tokenizer.apply_chat_template(
                prompt_messages, tokenize=True, add_generation_prompt=True
            )
            full_ids = tokenizer.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=False
            )
            if not isinstance(prompt_ids, list) or not isinstance(full_ids, list):
                raise TypeError("Tokenizer chat template did not return token ID lists")

            # Verify that the generation prompt is an exact prefix of the full conversation.
            prefix_len = 0
            for left, right in zip(prompt_ids, full_ids):
                if left != right:
                    break
                prefix_len += 1
            if prefix_len < max(1, len(prompt_ids) - 2):
                raise ValueError(
                    "Chat-template tokenization is not prefix-consistent. "
                    "Inspect chat_template.jinja before training; refusing to mask the wrong tokens."
                )
            if len(full_ids) > max_length:
                skipped_long += 1
                continue
            labels = [-100] * prefix_len + full_ids[prefix_len:]
            if not any(token != -100 for token in labels):
                continue
            self.items.append({
                "input_ids": full_ids,
                "attention_mask": [1] * len(full_ids),
                "labels": labels,
            })

        if not self.items:
            raise ValueError("No usable rows after tokenization/truncation. Increase --max-length or inspect data.")
        LOGGER.info("Tokenized %d rows; skipped %d over-length rows", len(self.items), skipped_long)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        return self.items[index]


class CausalLMCollator:
    def __init__(self, pad_token_id: int, pad_to_multiple_of: int = 8):
        self.pad_token_id = pad_token_id
        self.pad_to_multiple_of = pad_to_multiple_of

    def __call__(self, features):
        max_len = max(len(item["input_ids"]) for item in features)
        if self.pad_to_multiple_of:
            m = self.pad_to_multiple_of
            max_len = ((max_len + m - 1) // m) * m
        input_ids, attention_masks, labels = [], [], []
        for item in features:
            pad = max_len - len(item["input_ids"])
            input_ids.append(item["input_ids"] + [self.pad_token_id] * pad)
            attention_masks.append(item["attention_mask"] + [0] * pad)
            labels.append(item["labels"] + [-100] * pad)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_masks, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_training_args(args, output_dir: Path, has_eval: bool):
    params = inspect.signature(TrainingArguments.__init__).parameters
    kwargs = dict(
        output_dir=str(output_dir / "trainer"),
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.gradient_accumulation,
        learning_rate=args.learning_rate,
        weight_decay=0.01,
        warmup_ratio=0.03,
        lr_scheduler_type="cosine",
        logging_steps=5,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=2,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim="paged_adamw_8bit",
        report_to="none",
        bf16=torch.cuda.is_bf16_supported(),
        fp16=not torch.cuda.is_bf16_supported(),
        dataloader_num_workers=2,
        remove_unused_columns=False,
        seed=args.seed,
        data_seed=args.seed,
    )
    strategy_name = "eval_strategy" if "eval_strategy" in params else "evaluation_strategy"
    kwargs[strategy_name] = "steps" if has_eval else "no"
    if has_eval:
        kwargs["eval_steps"] = args.eval_steps
    # Keep only arguments supported by the installed Transformers version.
    accepted = set(params)
    kwargs = {key: value for key, value in kwargs.items() if key in accepted}
    return TrainingArguments(**kwargs)


def main():
    parser = argparse.ArgumentParser(description="QLoRA fine-tuning for RankIIT MathReason")
    parser.add_argument("--base-model", default=DEFAULT_BASE)
    parser.add_argument("--train", required=True)
    parser.add_argument("--valid", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--max-steps", type=int, default=-1, help="Use a small positive value only for smoke testing")
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--save-steps", type=int, default=100)
    parser.add_argument("--eval-steps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit(
            "CUDA GPU not detected. Run this QLoRA script on a Linux NVIDIA GPU instance; "
            "use your Mac for editing/data validation, not this 4-bit bitsandbytes training path."
        )

    train_rows = read_jsonl(args.train)
    valid_rows = read_jsonl(args.valid)
    errors = validate_train_valid(train_rows, valid_rows)
    if errors:
        raise SystemExit("Dataset validation failed:\n" + "\n".join(errors))
    if len(train_rows) < 100:
        LOGGER.warning("Only %d training rows. Treat this as a pipeline experiment, not a strong JEE model.", len(train_rows))
    if len(valid_rows) < 20:
        LOGGER.warning("Only %d validation rows. Validation metrics will be noisy.", len(valid_rows))

    output_dir = Path(args.output)
    adapter_dir = output_dir / "adapter"
    adapter_dir.mkdir(parents=True, exist_ok=True)

    LOGGER.info("Loading tokenizer: %s", args.base_model)
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    if not getattr(tokenizer, "chat_template", None):
        raise ValueError("Base tokenizer has no chat_template. Inspect the upstream chat_template.jinja before training.")

    train_dataset = TokenizedMathDataset(train_rows, tokenizer, args.max_length)
    valid_dataset = TokenizedMathDataset(valid_rows, tokenizer, args.max_length)

    compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )

    LOGGER.info("Loading quantized base model: %s", args.base_model)
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        quantization_config=quantization,
        torch_dtype=compute_dtype,
        device_map="auto",
        low_cpu_mem_usage=True,
    )
    model.config.use_cache = False
    model.config.pad_token_id = tokenizer.pad_token_id
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    expected_targets = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    module_leaf_names = {name.rsplit(".", 1)[-1] for name, _ in model.named_modules()}
    missing_targets = sorted(set(expected_targets) - module_leaf_names)
    if missing_targets:
        raise ValueError(f"Base model is missing expected Llama projection modules: {missing_targets}")

    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=expected_targets,
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    training_args = build_training_args(args, output_dir, has_eval=len(valid_dataset) > 0)
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=valid_dataset,
        data_collator=CausalLMCollator(tokenizer.pad_token_id),
    )

    LOGGER.info("Starting QLoRA: %d train rows, %d validation rows", len(train_dataset), len(valid_dataset))
    train_result = trainer.train()
    trainer.save_model(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    trainer.save_state()

    metadata = {
        "project": "RankIIT MathReason",
        "artifact_type": "QLoRA adapter; not a standalone full model",
        "base_model": args.base_model,
        "upstream_model_author": "Himanshu Nakrani",
        "train_file": str(Path(args.train)),
        "train_sha256": sha256(args.train),
        "valid_file": str(Path(args.valid)),
        "valid_sha256": sha256(args.valid),
        "train_records_raw": len(train_rows),
        "valid_records_raw": len(valid_rows),
        "train_records_tokenized": len(train_dataset),
        "valid_records_tokenized": len(valid_dataset),
        "max_length": args.max_length,
        "epochs": args.epochs,
        "max_steps": args.max_steps,
        "learning_rate": args.learning_rate,
        "batch_size": args.batch_size,
        "gradient_accumulation": args.gradient_accumulation,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lora_dropout": args.lora_dropout,
        "seed": args.seed,
        "hardware": torch.cuda.get_device_name(0),
        "cuda_version": torch.version.cuda,
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "started_or_saved_at_utc": datetime.now(timezone.utc).isoformat(),
        "train_metrics": train_result.metrics,
        "note": "Replace this note only with measured, independently reproduced results."
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "run_metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, default=str)
    LOGGER.info("Saved adapter to %s", adapter_dir)
    LOGGER.info("Saved run metadata to %s", output_dir / "run_metadata.json")


if __name__ == "__main__":
    main()
