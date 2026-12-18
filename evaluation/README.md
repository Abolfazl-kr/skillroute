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

## Metrics

`agent evaluate` checks the canonical SHA-256 of all 15 cases before selecting
a split. Each strategy uses the same compact routing benchmark schema and
prompt framing. Only the original request and public skill descriptions reach
the model. Execution handlers do not run. The report omits prompts, raw
completions, credentials and reasoning.

- Accuracy counts exact status and skill multiplicity. For expected chains
  the order must also match. Parallel order is irrelevant. Fallback cases
  require the correct status and no steps. Mode is scored independently.
- Mode accuracy covers the 12 cases with expected work. A reversed chain
  can have the correct mode and incorrect skill order. A valid plan with
  the right skills but wrong dependency loses the mode point.
- Persian, multi-intent and holdout accuracy use the same routing rule.
  The full dataset has 8 Persian cases, 4 expected two-step cases (including
  repeated skills) and 9 holdout cases. All denominators follow the split.
- Semantic and hybrid use three candidates at most, within the metadata
  budget. Recall@3 averages the fraction of distinct required skills found
  per eligible case. Its numerator sums these fractions. Retrieval failures
  contribute zero. A later model failure preserves the retrieved candidates.
  The three no-skill cases are excluded. Direct has no ranked retrieval,
  so its recall and any metric with an empty denominator have null percent.
- Technical failures, invalid plans and timeouts remain in accuracy denominators
  and appear in `failed_requests`. A live run with failed requests emits its
  report and exits 1. Ordinary wrong predictions do not cause an error exit.
  Usage totals include retries and identify missing data. Dollar values are
  decimal strings. Estimates use the configured hypothetical reference rates.

[Fixtures](fixtures.json) are separate scripted responses keyed by case ID.
The direct fixture deliberately times out on SR-08 and reverses the chain on
SR-09. Its scoring check is 13/15. The fixture encoder forces semantic ties.
A scripted prediction outside the retrieved candidates is an invalid plan.
These synthetic checks provide no model or retrieval performance evidence.

Live runs use one provider and model per report. The Ollama tag must be
installed. The runner checks its digest before and after routing and rejects
a changed digest or mismatched attempt model. Identity or setup failures
abort the run. The UTC date, strategy, split, settings and identity belong
to that run only. Never pool reports across models or combine fixture
metrics with live results. No submission-eligible result is claimed.
