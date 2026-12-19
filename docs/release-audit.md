# Final release audit

Audit date: 2026-12-19. This report distinguishes inspected implementation
evidence from documentation claims. No live provider result was rerun during
this audit unless explicitly stated.

## Requirement verification

| Area | Status | Inspected evidence and remaining work |
| --- | --- | --- |
| Skill routing | Verified | `routing.py`, typed decisions in `contracts.py`, plan validation in `plans.py`, and offline router/graph tests. |
| Exactly four skills | Verified | Four packaged manifests and trusted handlers are registered and registry tests reject invalid or duplicate registrations. |
| Real arithmetic tool execution | Verified | `calculator.py` extracts while `arithmetic.py` parses and computes with `Decimal`; tests verify tool calls and rejection of executable syntax. |
| Single-skill execution | Verified | Graph and CLI integration tests exercise one selected node and its unchanged result. |
| Parallel execution | Verified | Graph tests use synchronization barriers, reversed completion and plan-order aggregation. |
| Sequential execution | Verified | Graph tests verify dependency dispatch and exact prior-result transfer. |
| Step-level instruction isolation | Verified | Each handler loads only its selected template and receives typed step arguments; transfer and quoted-instruction tests inspect model requests. |
| Plan validation before execution | Verified | Invalid IDs, sources, dependencies, cycles, forward references and excessive steps are rejected before handlers; tests assert zero dispatch. |
| Clarification and unsupported handling | Verified | Both statuses require no steps and graph/CLI tests assert no handler execution. Live output quality remains model-dependent. |
| Repeated instances of one skill | Verified | Outcomes are keyed by step ID and tests cover two calculator steps and duplicate-outcome rejection. |
| Scalable semantic retrieval | Verified | Local E5, bounded top-k metadata, token budget, BM25/RRF hybrid mode and 4–100 entry benchmarks were inspected. Retrieval can still miss candidates. |
| Provider abstraction | Partially verified | `LLMClient` is injected and Ollama is isolated in its adapter. Settings reserve OpenRouter, but no packaged cloud adapter exists, as intended by the prototype scope. |
| Environment configuration | Verified | `Settings`, `.env.example`, Compose mappings and README table agree. Secrets are hidden and local HTTP is restricted. |
| Token/cost accounting | Verified | Every attempt is recorded once; reported and hypothetical costs remain separate; partial/zero cases have focused tests. |
| Execution tracing | Verified | Structured and Rich renderers expose ranks, plans, modes, timings, attempts, counts and totals without raw prompts. |
| Docker configuration | Verified | Multi-stage Python 3.12 image, locked install, non-root UID, no published ports and optional cache volume are present. Container execution was not rerun in this increment. |
| Test architecture | Verified | Unit/integration/live markers, deterministic doubles, installed-wheel smoke and CI separation were inspected. |
| Evaluation and holdout data | Verified | Frozen 15-case bilingual dataset, schema, development/holdout labels, scorer, local reports and freeze checksum are present. |
| AI usage disclosure | Verified | README and `docs/ai-usage.md` describe assistance and separate fixtures from measurements. |
| Public repository readiness | Partially verified | Fresh-install docs, pinned encoder setup and artifact ignores are complete. REQ-06 remains failed, the public URL is still a placeholder, and dangling large objects still require approved cleanup. |

The implementation audit therefore does not override the README delivery
blocker: the measured `qwen4:latest` has 56,376,690,560 total parameters and
does not satisfy the at-most-35B requirement.

## Repository size investigation

Measurements used filesystem reads rather than Git commands, as required by
`AGENTS.md`. The index and loose object headers were parsed read-only. Before
moving root model artifacts, the complete directory was 965,795,963 bytes.
After moving them outside the checkout:

| Scope | Bytes | Interpretation |
| --- | ---: | --- |
| Complete directory after artifact move | 834,041,533 | Working directory plus `.git`; dominated by local environment and object database. |
| Working tree excluding `.git` | 748,009,641 | Includes ignored `.venv` and caches. |
| Release files excluding `.git`, `.venv`, tool caches and test results | 1,945,102 | Source, tests, docs, lockfile and small frozen reports. |
| `.git` | 86,031,892 | Local metadata; no packfiles were present. |
| `.git/objects` | 85,894,966 | 436 loose object files totaling 85,047,094 compressed bytes. |

The two significant loose objects are not in the current index and are not
reachable from any inspected local ref or named by any inspected loose commit
tree. They are dangling artifacts, not meaningful source history:

| Last known path | Uncompressed | Loose bytes | Current index | Reachable history | Required source | Reproducible | Action |
| --- | ---: | ---: | --- | --- | --- | --- | --- |
| `model_int8.onnx` | 114,929,664 | 79,997,483 | No | No | No | Downloadable, but this copy has unverified SHA-256 `f397a004…` | Preserve backup until review, then prune dangling object. |
| `tokenizer.json` | 17,082,730 | 4,295,833 | No | No | No | Yes, pinned upstream SHA-256 `0b44a9d7…` | Preserve backup until review, then prune dangling object. |
| `.venv/` | about 706 MB | N/A | Ignored | N/A | No | Recreated by `uv sync --locked` | Keep local or recreate; never publish/copy. |
| `.mypy_cache/` | about 37 MB | N/A | Ignored | N/A | No | Recreated by mypy | Exclude; local deletion is optional. |
| `test-results/` | about 2.2 MB | N/A | Ignored after this increment | N/A | No | Recreated by live tests | Exclude while preserving small reviewed reports under `evaluation/local/`. |

The former root files are recoverable at
`/tmp/skillroute-root-assets-backup-20261219/`. The valid encoder cache at
`~/.cache/skillroute/multilingual-e5-small` was verified and left untouched.
The repository now ignores common model formats and generated results.

## Cleanup decision and release gate

No reachable-history rewrite appears necessary. The size target should be met
by expiring references to the two confirmed dangling objects and pruning loose
objects, but object cleanup is deliberately pending explicit developer
approval. Before cleanup, retain the external backup and independently confirm
that no desired reflog recovery point depends on these objects. After approved
cleanup, remeasure the complete `.git` directory, object database and a fresh
clone; do not delete the backup until the clone and release checks pass.

The final public release additionally needs an eligible at-most-35B free-access
model, repeated production validation under that exact identity, a real public
clone URL in the README and a clean-machine clone test.
