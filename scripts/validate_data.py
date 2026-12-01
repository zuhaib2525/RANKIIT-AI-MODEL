#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rankiit_math.data import read_jsonl, validate_train_valid


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate RankIIT MathReason JSONL datasets")
    parser.add_argument("--train", required=True)
    parser.add_argument("--valid", required=True)
    args = parser.parse_args()

    train = read_jsonl(args.train)
    valid = read_jsonl(args.valid)
    errors = validate_train_valid(train, valid)
    if errors:
        print("DATASET VALIDATION FAILED")
        for error in errors:
            print(f" - {error}")
        return 1

    print("DATASET VALIDATION PASSED")
    print(f"Train records: {len(train)}")
    print(f"Validation records: {len(valid)}")
    print("Reminder: validation cannot verify the truth of a solution or the legal status of a source.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
