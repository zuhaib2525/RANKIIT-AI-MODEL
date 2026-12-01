import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rankiit_math.data import read_jsonl, validate_train_valid, make_completion, make_messages


def test_smoke_data_passes_validation():
    train = read_jsonl(ROOT / "data/examples/train.smoke.jsonl")
    valid = read_jsonl(ROOT / "data/examples/valid.smoke.jsonl")
    assert validate_train_valid(train, valid) == []


def test_completion_has_final_answer():
    row = read_jsonl(ROOT / "data/examples/train.smoke.jsonl")[0]
    completion = make_completion(row)
    assert "<think>" in completion
    assert "Final answer: 36 cm^2" in completion


def test_messages_roles():
    row = read_jsonl(ROOT / "data/examples/train.smoke.jsonl")[0]
    messages = make_messages(row)
    assert [message["role"] for message in messages] == ["system", "user", "assistant"]


def test_train_valid_overlap_is_detected():
    train = read_jsonl(ROOT / "data/examples/train.smoke.jsonl")
    valid = [dict(train[0])]
    errors = validate_train_valid(train, valid)
    assert any("leakage" in error for error in errors)
