# Routing evaluation

Use only the six `development` records in [cases.json](cases.json) for tuning.
The nine `holdout` records are reserved for final evaluation. The offline test
pins their IDs, text and annotations by SHA-256, ignoring JSON formatting and
record order. Keep the digest fixed. The split is public and relies on reviewers
keeping holdout examples out of tuning, retrieval examples and model prompts.

At evaluation time pass only the `prompt` string to the router. Read `expected`
separately for scoring. Language describes the request. Each entry in `steps`
counts once, including repeated skills. A null `depends_on` means original input
and 1 means the first result. Translation targets and numeric results belong to
individual steps. Fallback reasons annotate the dataset only.

Report the full 15-case result per [DEC-10](../docs/spec.md#dec-10--evaluation-and-routing-benchmark)
and identify the holdout result separately. Validate the [schema](cases.schema.json)
and dataset with `uv run --offline --locked pytest tests/unit/test_evaluation.py`
after syncing dependencies.
