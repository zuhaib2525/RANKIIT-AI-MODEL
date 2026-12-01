# Dataset instructions

Create `train.jsonl`, `valid.jsonl`, and `test.jsonl`. One JSON object per line.

Required fields:

- `id`: stable unique ID
- `question`: problem statement
- `solution`: verified step-by-step solution (training split only)
- `final_answer`: canonical answer string
- `subject`: use `Mathematics` for this project
- `topic`: syllabus concept, e.g. `Differential calculus`
- `difficulty`: integer 1–5
- `source`: provenance of this record
- `rights_basis`: e.g. `original`, `CC-BY-4.0`, or `written-permission`

The `data/examples/*.jsonl` files are tiny synthetic examples for code smoke tests only. They are not JEE questions, not an adequate training corpus, and not evidence of model quality.

Recommended first serious dataset: 1,000–3,000 rights-cleared, manually checked JEE-style problems, with 100–300 validation examples. Keep test questions separate. Remove exact and near-duplicate questions across splits. Store raw source references and review notes outside public files if they contain restricted or personal information.
