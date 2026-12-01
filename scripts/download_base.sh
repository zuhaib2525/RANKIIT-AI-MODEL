#!/usr/bin/env bash
set -euo pipefail

MODEL_ID="himanshunakrani9/TinyMathReason-1B-sft"
DEST="${1:-models/TinyMathReason-1B-sft}"

command -v hf >/dev/null 2>&1 || {
  echo "Hugging Face CLI not found. Install huggingface_hub in your active environment." >&2
  exit 1
}

mkdir -p "$DEST"
hf download "$MODEL_ID" \
  --include "model.safetensors" \
            "config.json" \
            "generation_config.json" \
            "tokenizer.json" \
            "tokenizer_config.json" \
            "special_tokens_map.json" \
            "chat_template.jinja" \
  --local-dir "$DEST"

echo "Base model files downloaded to: $DEST"
