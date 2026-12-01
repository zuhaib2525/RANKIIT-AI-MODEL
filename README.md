# RankIIT MathReason — JEE-focused fine-tuning project

> **Status:** implementation scaffold. No RankIIT fine-tuning run has been performed yet.

RankIIT MathReason is a planned JEE Mathematics adaptation of the 1.12B TinyMathReason SFT checkpoint. The project trains a new LoRA adapter on a curated, rights-cleared JEE-style dataset and evaluates it against the unchanged upstream checkpoint.

## What is original in this repository

The RankIIT-specific work is intended to be:

- the JEE-focused training corpus and its provenance records;
- the dataset validation and deduplication rules;
- the fine-tuning configuration and reproducible training run;
- evaluation predictions, metrics, error analysis, and ablations;
- the RankIIT integration and demo.

The base model, its original pretraining/SFT, and its model architecture were developed by the upstream author. This project does **not** claim those contributions as RankIIT work. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Base checkpoint

Default base model: [`himanshunakrani9/TinyMathReason-1B-sft`](https://huggingface.co/himanshunakrani9/TinyMathReason-1B-sft).

Its public model card describes a 1.12B-parameter Llama-style model with 22 layers, hidden size 2,048, 16 query heads, 4 KV heads, 4,096-token context, and BF16 weights. It reports previous SFT on general mathematical instruction data. Its reported benchmark scores are low; establish a local baseline before training and do not assume fine-tuning will improve results.

The upstream repository/archive has inconsistent pretraining-token descriptions in different documents (57B vs. 300B). This project therefore does not repeat either figure as independently verified fact. Refer to the upstream model card and source repository for provenance.

## Training method

This scaffold uses **QLoRA supervised fine-tuning**:

1. Load the upstream checkpoint in 4-bit NF4.
2. Freeze the base model.
3. Train LoRA adapters on attention and MLP projection layers.
4. Mask prompt tokens from the training loss; compute loss on tutor completions.
5. Save the adapter, tokenizer, configuration, run metadata, and Trainer logs.

The output is an adapter, not a newly pretrained full model. The resulting artifact should be described as a RankIIT fine-tuned adapter based on TinyMathReason-1B-SFT.

## Hardware

- Your MacBook M3 Pro is suitable for editing code, data validation, and small CPU tests.
- For the included 4-bit `bitsandbytes` QLoRA path, use a Linux machine with an NVIDIA CUDA GPU. A 16 GB GPU may work with batch size 1 and sequence length 1,024–2,048; 24 GB is more comfortable. Actual memory depends on sequence length, attention implementation, and library versions.
- Do not expect this QLoRA script to run on macOS/MPS. The documented `bitsandbytes` NF4 path is intended for CUDA here.

## 1. Create the dataset

Create two JSONL files:

- `data/train.jsonl`
- `data/valid.jsonl`

Each line must be a JSON object with these fields:

```json
{
  "id": "jee-math-000001",
  "question": "An original or rights-cleared JEE-style question...",
  "solution": "A step-by-step, checked solution...",
  "final_answer": "The final answer in a canonical form",
  "subject": "Mathematics",
  "topic": "Quadratic equations",
  "difficulty": 2,
  "source": "self-authored | dataset-name | paper-reference",
  "rights_basis": "original | license-and-version | written-permission"
}
```

`data/examples/` contains only tiny synthetic smoke-test records. They are not a meaningful training corpus and must not be described as JEE data.

Recommended first real run:

- 1,000–3,000 carefully checked training examples;
- 100–300 validation examples from a different split;
- a held-out test set never used for training or hyperparameter selection.

Prefer original questions authored for this project, or datasets whose terms explicitly permit your intended use. Keep a source and rights record for every imported item. Do not redistribute copyrighted exam PDFs or proprietary solutions without permission.

## 2. Install on a CUDA training machine

Use Python 3.10 or 3.11 in a fresh Linux virtual environment. Install a CUDA-compatible PyTorch build for the machine first, then:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Check CUDA:

```bash
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CUDA not found')"
```

The training script exits if CUDA is unavailable.

## 3. Download only the base-model files

Install/login to Hugging Face CLI if needed, then run:

```bash
hf auth login
bash scripts/download_base.sh
```

The model weights are several gigabytes. The command filters out the upstream training-data backups and logs.

## 4. Validate the dataset

```bash
python scripts/validate_data.py --train data/train.jsonl --valid data/valid.jsonl
```

This checks required fields, empty values, duplicate IDs/questions, malformed JSONL, difficulty range, and train/validation overlap.

## 5. Run a short smoke test

The example files contain only a few synthetic examples. Use them only to verify the code path, not to produce a portfolio result:

```bash
python scripts/train_qlora.py \
  --train data/examples/train.smoke.jsonl \
  --valid data/examples/valid.smoke.jsonl \
  --output outputs/smoke-test \
  --max-steps 3 \
  --max-length 512
```

A short smoke test only proves that the pipeline runs. It is not a meaningful training result.

## 6. Run the actual RankIIT fine-tuning

```bash
python scripts/train_qlora.py \
  --train data/train.jsonl \
  --valid data/valid.jsonl \
  --output outputs/rankiit-mathreason-1b-qlora \
  --epochs 2 \
  --max-length 2048 \
  --lora-r 16 \
  --lora-alpha 32 \
  --learning-rate 1e-4 \
  --batch-size 1 \
  --gradient-accumulation 16
```

Start with one epoch if the dataset is small. Compare validation loss and task metrics; do not increase epochs just to make training look substantial. Watch for overfitting.

## 7. Run inference

```bash
python scripts/infer.py \
  --adapter outputs/rankiit-mathreason-1b-qlora/adapter \
  --question "A quadratic equation has roots 2 and 5. Find the equation."
```

## 8. Evaluate before and after

Prepare a held-out JSONL file with the same schema at `data/test.jsonl`. Run the evaluator twice:

```bash
# Upstream baseline
python scripts/evaluate.py \
  --model himanshunakrani9/TinyMathReason-1B-sft \
  --test data/test.jsonl \
  --output outputs/eval_base.jsonl

# RankIIT adapter
python scripts/evaluate.py \
  --model himanshunakrani9/TinyMathReason-1B-sft \
  --adapter outputs/rankiit-mathreason-1b-qlora/adapter \
  --test data/test.jsonl \
  --output outputs/eval_rankiit.jsonl
```

The included exact-match metric is intentionally conservative and can undercount mathematically equivalent forms. Review samples manually and report the metric definition. Add a symbolic verifier only after testing it on the exact answer formats in your data.

## 9. Evidence required before publishing

Publish only after the actual run exists:

- `outputs/.../adapter/adapter_model.safetensors` and `adapter_config.json`;
- `run_metadata.json` with base model, dataset hashes, hyperparameters, hardware, versions, seed, and timestamps;
- training and validation logs;
- baseline and fine-tuned prediction files;
- metrics with exact definitions;
- a data card and model card with provenance and limitations.

Never invent accuracy, dataset size, compute time, or training claims. If the fine-tuned model does not beat the baseline, report that result and investigate it.

## Repository structure

```text
rankiit-mathreason/
├── README.md
├── THIRD_PARTY_NOTICES.md
├── MODEL_CARD_TEMPLATE.md
├── requirements.txt
├── .gitignore
├── data/
│   ├── README.md
│   └── examples/
│       ├── train.smoke.jsonl
│       └── valid.smoke.jsonl
├── docs/
│   ├── experiment_protocol.md
│   └── dataset_governance.md
├── scripts/
│   ├── download_base.sh
│   ├── validate_data.py
│   ├── train_qlora.py
│   ├── infer.py
│   └── evaluate.py
├── src/rankiit_math/
│   ├── __init__.py
│   └── data.py
└── tests/
    └── test_data.py
```

## Upstream citations

- Original code and end-to-end research project: [himanshu-nakrani/TinyMathReason-1B](https://github.com/himanshu-nakrani/TinyMathReason-1B).
- Base SFT checkpoint: [himanshunakrani9/TinyMathReason-1B-sft](https://huggingface.co/himanshunakrani9/TinyMathReason-1B-sft).
- QLoRA/PEFT concept and implementation docs: [Hugging Face PEFT integration](https://huggingface.co/docs/trl/en/peft_integration).
- External evaluation reference: [JEEBench (DAIR, IIT Delhi)](https://github.com/dair-iitd/jeebench). Keep its test questions held out; check dataset terms before redistributing its data.
