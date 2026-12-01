#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from _bootstrap import bootstrap
bootstrap()
from rankiit_math.data import read_jsonl

DEFAULT_BASE = "himanshunakrani9/TinyMathReason-1B-sft"


def normalize_answer(text: str) -> str:
    text = text.strip().lower()
    text = re.sub(r"^final answer\s*:\s*", "", text)
    text = text.replace("\\\\", "")
    text = re.sub(r"\s+", "", text)
    text = text.strip(".$;:")
    return text


def extract_final(text: str) -> str:
    matches = re.findall(r"final answer\s*:\s*(.+)", text, flags=re.IGNORECASE)
    return matches[-1].strip().splitlines()[0] if matches else text.strip().splitlines()[-1]


def main():
    parser = argparse.ArgumentParser(description="Evaluate base or RankIIT adapter on held-out JSONL")
    parser.add_argument("--model", default=DEFAULT_BASE)
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--test", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("Evaluation script expects a CUDA GPU. For a CPU smoke test, use a smaller test harness.")
    rows = read_jsonl(args.test)
    tokenizer_source = args.adapter or args.model
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_source, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype, device_map="auto")
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()

    results = []
    correct = 0
    for index, row in enumerate(rows, start=1):
        messages = [
            {"role": "system", "content": "You are a careful JEE Mathematics solver. Explain key steps and end with 'Final answer:'."},
            {"role": "user", "content": row["question"]},
        ]
        input_ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_tensors="pt").to(model.device)
        with torch.no_grad():
            generated = model.generate(
                input_ids, max_new_tokens=args.max_new_tokens, do_sample=False,
                repetition_penalty=1.05, eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.pad_token_id,
            )
        response = tokenizer.decode(generated[0, input_ids.shape[1]:], skip_special_tokens=True)
        prediction = extract_final(response)
        reference = str(row["final_answer"])
        is_correct = normalize_answer(prediction) == normalize_answer(reference)
        correct += int(is_correct)
        results.append({
            "id": row.get("id", str(index)),
            "topic": row.get("topic", "unknown"),
            "prediction": prediction,
            "reference": reference,
            "exact_match": is_correct,
            "response": response,
        })
        print(f"[{index}/{len(rows)}] exact_match={is_correct}")

    accuracy = correct / len(rows) if rows else 0.0
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for row in results:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = {
        "model": args.model,
        "adapter": args.adapter,
        "test_file": str(args.test),
        "num_examples": len(rows),
        "exact_match_accuracy": accuracy,
        "metric_note": "String-normalized exact match only; mathematically equivalent forms may be scored wrong.",
        "predictions_file": str(output_path),
    }
    summary_path = output_path.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
