---
language:
- en
library_name: peft
pipeline_tag: text-generation
base_model: himanshunakrani9/TinyMathReason-1B-sft
tags:
- rankiit
- mathematics
- jee
- lora
- qlora
- fine-tuning
---

# RankIIT MathReason-1B (QLoRA adapter)

## Status

Replace this template only after a real training run. Fill every bracketed field using run metadata and measured results. Do not claim results that have not been produced.

## Summary

A JEE Mathematics-focused LoRA adapter fine-tuned by [author/team] on [date] from `himanshunakrani9/TinyMathReason-1B-sft`.

## Base model and attribution

The base checkpoint and original model architecture/training are by Himanshu Nakrani. See https://huggingface.co/himanshunakrani9/TinyMathReason-1B-sft and https://github.com/himanshu-nakrani/TinyMathReason-1B.

## RankIIT contributions

- Training dataset: [N records; provenance and rights summary]
- Training code/configuration: [commit]
- Fine-tuning method: QLoRA / NF4 / LoRA settings [fill from run]
- Hardware and software: [fill from run]
- Training duration and steps: [fill from run]

## Evaluation

| Dataset | Base score | RankIIT score | Metric definition |
|---|---:|---:|---|
| Held-out JEE-style test set | [ ] | [ ] | [ ] |
| External benchmark (if permitted) | [ ] | [ ] | [ ] |

Include dataset size, split policy, prompt template, decoding settings, answer parser, confidence intervals where feasible, and examples of failures.

## Limitations

This adapter inherits the limitations of its base model. Fine-tuning does not guarantee correctness on JEE questions. Evaluation is limited to the reported datasets and settings.

## Intended use

Research and educational experimentation. It is not a substitute for teacher review or authoritative answer keys.
