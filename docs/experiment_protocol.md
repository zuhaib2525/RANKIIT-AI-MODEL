# RankIIT MathReason experiment protocol

## Research question

Does JEE-focused supervised fine-tuning of TinyMathReason-1B-SFT improve performance on unseen JEE-style mathematics questions, relative to the unchanged upstream checkpoint?

## Hypotheses

- H1: The RankIIT adapter improves exact-answer accuracy on a held-out, rights-cleared JEE Mathematics test set.
- H2: Improvements are not limited to one topic or question format.
- H3: The adapter does not materially increase malformed responses or empty final answers.

These are hypotheses, not results.

## Dataset design

1. Collect or author examples with explicit provenance and rights basis.
2. Use training examples only in `train.jsonl`.
3. Use `valid.jsonl` for model-selection and hyperparameter changes.
4. Freeze `test.jsonl` before training; evaluate it only after configuration is locked.
5. Normalize and deduplicate questions across all splits. Keep near-duplicate detection as a separate manual review because exact string normalization is not enough.
6. Record subject, topic, difficulty, question type, source, source URL or reference, licence/permission, and verifier/reviewer.
7. Store a SHA-256 hash for each split in the run metadata.

Target initial corpus: 1,000–3,000 train examples, 100–300 validation examples, and at least 200 held-out test examples. Higher quality and independent verification matter more than a large raw count.

## Baselines

- Baseline A: upstream `TinyMathReason-1B-sft` with no adapter.
- Model B: same base with RankIIT QLoRA adapter.
- Optional ablation C: LoRA rank 8 vs rank 16; only run after the first experiment is reproducible.

Use identical test prompts, decoding settings, answer extraction, and metric implementations for every model.

## Metrics

Primary: string-normalized exact-match accuracy on the final-answer field.

Secondary:

- per-topic accuracy;
- empty/unparseable final-answer rate;
- average generated token count;
- response repetition rate;
- human-reviewed correctness sample.

Exact match is not mathematical equivalence. Report it as defined. For symbolic expressions, add a separately validated symbolic-equivalence checker and document its supported expression grammar.

## Training starting point

- Method: QLoRA, NF4 quantization, double quantization.
- Target modules: q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj.
- LoRA rank: 16; alpha: 32; dropout: 0.05.
- Learning rate: 1e-4 starting point for adapter-only training.
- Max sequence: 2,048 tokens.
- Micro-batch: 1; gradient accumulation: 16.
- Epochs: start at 1–2; select using validation loss and task metrics.
- Seed: 42.

These are initial settings, not guaranteed optimal hyperparameters. Change one factor at a time and record each run.

## Acceptance criteria

Do not publish a success claim unless:

- train and validation data pass the validator;
- no held-out test data appears in training or tuning;
- adapter loads with the declared base model;
- the base and adapter are tested with identical inference settings;
- all predictions and summary metrics are saved;
- the measured result and failure cases are documented.

A useful first target is a reproducible positive improvement over the base model on the held-out set, with no severe regression on core topics. If the adapter does not improve, report it and iterate rather than altering the test set.
