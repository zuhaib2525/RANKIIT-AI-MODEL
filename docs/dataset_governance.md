# Dataset governance checklist

For every dataset source, record:

- dataset name and version;
- URL or stable paper/reference;
- licence and exact permitted uses;
- whether derivatives and model training are permitted;
- attribution requirements;
- whether redistribution is permitted;
- date downloaded;
- fields extracted;
- transformations performed;
- SHA-256 of the downloaded source file or manifest.

For every training row, retain `source` and `rights_basis` fields. Prefer original problems authored for RankIIT or content with explicit training rights. Do not assume that a public PDF or exam paper is automatically licensed for model training or redistribution.

## Benchmarks are not training data

DAIR-IIT Delhi's JEEBench contains 515 challenging pre-engineering questions from JEE Advanced and is presented as an evaluation benchmark in its EMNLP 2023 repository. Keep it held out from training and hyperparameter selection. Check the repository/data terms and copyright status before redistributing the underlying question text. Cite its paper if used.

NalandaJEENEETBench identifies its dataset as CC BY-NC 4.0 and has access restrictions; its card says not to redistribute and directs commercial licensing enquiries to the provider. Do not use it for a commercial product or redistribute its data without the relevant permission/licence.

## Quality controls

- A subject-matter reviewer checks every answer key and solution.
- A second independent checker reviews a sample and all ambiguous/problematic examples.
- Remove duplicates and paraphrase leakage across train/validation/test.
- Keep the test set frozen.
- Do not treat generated or synthetic records as expert-verified unless they have actually been checked.
