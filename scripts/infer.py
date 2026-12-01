#!/usr/bin/env python3
from __future__ import annotations

import argparse
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_BASE = "himanshunakrani9/TinyMathReason-1B-sft"


def main():
    parser = argparse.ArgumentParser(description="Run RankIIT MathReason adapter inference")
    parser.add_argument("--base-model", default=DEFAULT_BASE)
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--question", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.adapter, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=dtype,
        device_map="auto",
    )
    model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()
    messages = [
        {"role": "system", "content": "You are RankIIT MathReason, a careful JEE Mathematics tutor. Explain key steps and end with 'Final answer:'."},
        {"role": "user", "content": args.question},
    ]
    input_ids = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, return_tensors="pt"
    ).to(model.device)
    with torch.no_grad():
        generated = model.generate(
            input_ids,
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
            repetition_penalty=1.05,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )
    completion = generated[0, input_ids.shape[1]:]
    print(tokenizer.decode(completion, skip_special_tokens=True))


if __name__ == "__main__":
    main()
