# SkillRoute

SkillRoute is a Persian and English CLI for routing tasks. The package includes
an async Ollama adapter and an offline scripted client. See the [specification](docs/spec.md)
for planned behavior and [AI usage](docs/ai-usage.md) for development disclosures.

## Quick start

Install uv 0.9.9 or later and run these commands from the project root.
uv can download Python 3.12 if needed. The first sync needs network access
unless the interpreter and locked packages are already cached.

```sh
uv sync --locked
uv run --offline --locked python -I -c "import skillroute; print(skillroute.__file__)"
```

The import should print the path to `skillroute/__init__.py`. No credentials
or environment file are required for import or help.

## Run a request

Run `uv run agent chat --help` for the installed options. Before sending a
request, [prepare the local encoder](#prepare-the-local-encoder) and start
[Ollama with the selected model](#local-model-access). Quote one prompt or
omit it to read all of stdin, including line breaks.

```sh
uv run agent chat "۱۵ درصد از ۲۴۰ چقدر است؟"
printf '%s' 'Translate "A new day" into Persian.' | uv run agent chat --trace
uv run agent chat --json "سلام"
uv run agent chat --trace --json "Calculate 9 * 8 and explain rain."
```

By default the command prints only the answer. `--json` emits one object with
`status` and `output`. Adding `--trace` includes a nested `trace` object in that
same JSON document. USD values and rates use decimal strings to preserve small
amounts. Missing values are null. Exit codes are 0 for success, clarification
or unsupported requests, 1 for technical or execution failures including
partial failures, and 2 for missing input or usage errors.

### Read a trace

`--trace` is safe to use locally without any API key. The CLI disables external
LangSmith tracing while invoking the graph. The local report excludes prompt
payloads, raw completions, hidden reasoning and credentials. Use only a public
label for the rate source. The answer itself can contain supplied content.
For sensitive input, prefer stdin to keep it out of shell arguments.

The report shows provider, configured model, candidate ranks, mode and step
dependencies. Each model attempt has a numbered row, including retries.
Unnumbered rows show stages and actual math calls. A dash means inapplicable,
N/A means unknown, and a reported zero means the provider explicitly reported
zero. Local Ollama billing is N/A. [Reference estimates](#request-accounting)
are hypothetical. Partial totals show known attempts over all attempts.
Wall time includes local index setup and graph execution. Stage durations
can overlap or include nested calls and should not be added together.
Narrow terminals use a compact table. Set `NO_COLOR=1` for plain output.

## Docker CLI

Use Docker Compose v2 from the project root. Both image stages use
`python:3.12-slim`. The builder runs uv 0.9.9 against `uv.lock` and installs
the package non-editably with production dependencies. Only the installed
environment enters the runtime image. The CLI runs as UID 10001, publishes
no ports and exits after each request. Compose maps explicit runtime settings
from the shell or project `.env`. No credentials or model files are needed
for help or the offline smoke test.

```sh
docker compose config --quiet
docker compose -f compose.yaml -f compose.linux.yaml config --quiet
docker compose build agent
docker compose run --rm agent --help
docker compose run --rm agent chat --help
docker compose --env-file /dev/null run --rm -T --entrypoint python agent -I - < tests/installed_smoke.py
```

The smoke test checks the installed resources, CPU runtime, writable cache,
user ID and UTF-8 CLI with a fake encoder and client. It makes no downloads.
Use a POSIX shell for the redirection examples. The entrypoint is `agent`,
so put its command and flags after the service name.

### Prepare the container cache once

The first encoder download is explicit and requires network access. The
following command downloads just the two [E5 files](#prepare-the-local-encoder)
(about 135 MB) into the named `embeddings` volume. Skip it when the files are
already present. The host's `EMBEDDING_CACHE_DIR` is separate.

```sh
docker compose run --rm -T --entrypoint python agent -I - <<'PYTHON'
import os
from pathlib import Path
from urllib.request import urlretrieve

cache = Path(os.environ["EMBEDDING_CACHE_DIR"])
base = "https://huggingface.co/Xenova/multilingual-e5-small/resolve/main/"
for remote in ("tokenizer.json", "onnx/model_int8.onnx"):
    target = cache / Path(remote).name
    if not target.exists():
        temp = target.with_suffix(".part")
        urlretrieve(base + remote, temp)
        temp.replace(target)
PYTHON
```

Later runs reuse the volume across `run --rm` invocations and image rebuilds
in the same Compose project. An empty or removed volume needs preparation
again. Ordinary chat never fetches weights. Keep Ollama and its already
installed chat model outside the image.

### Reach the existing Ollama server

On Docker Desktop use the default configuration when the host service is
reachable at `http://host.docker.internal:11434`. The Compose-specific
`DOCKER_LLM_BASE_URL` controls the container destination. Local `uv run`
keeps its own `LLM_BASE_URL`, normally `http://127.0.0.1:11434`. A bridged
container's loopback points to itself. Do not expose Ollama publicly.

```sh
docker compose run --rm agent chat --trace "۱۵ درصد از ۲۴۰ چقدر است؟"
printf '%s' 'سلام، حالت چطور است؟' | docker compose run --rm -T agent chat --json
```

On native Linux, if Ollama listens only on the Docker host's loopback,
opt into the override **only for trusted local development**. Host networking
lets the container reach other host services too. The override explicitly
sets the container URL to `http://127.0.0.1:11434` without publishing ports.

```sh
docker compose -f compose.yaml -f compose.linux.yaml run --rm agent chat --trace "سلام"
```

With a VM or remote Docker engine, host networking refers to the engine's
host. Its loopback may be inside the VM, separate from the machine running
the CLI. Desktop hostname reachability also depends on the VM and firewall.
If the existing loopback service is unreachable, use the local CLI on the
Ollama host. The Compose project does not start a server or pull chat models.
Exit codes and JSON output follow the [local CLI](#run-a-request).

## Skill registry

Call `build_registry(handlers)` from `skillroute.registry` with trusted async
handlers keyed by `summarizer`, `translator`, `calculator` and `general_chat`.
The registry validates packaged JSON metadata and binds input contracts in
Python. Each handler receives validated arguments and optional execution
instructions. The execution graph uses all four registered skills.

Use `skill.manifest.search_text()` for bilingual retrieval and
`skill.manifest.routing` for compact routing metadata. Iterate
`registry.items()` to construct execution nodes. Calling `skill.execute(args)`
validates the resolved input before loading the selected prompt. The
calculator uses a local arithmetic tool for all numeric answers.

### Text skills

Use `request_registry(client, original_query)` once per request. Each text
handler sends its selected template as a system instruction. The JSON user
message holds the selected source or chat message and the query split around
that content. Joining the parts with the selected content restores the exact
query. A separate prior result leaves the query intact. Translation requires
a nonblank target language before any model call.

The [initial summary template](docs/prompts/summarizer.v1.txt) and
[synthetic example](examples/summary.json) are separate from evaluation
cases. The [current template](src/skillroute/catalog/summarizer.txt) clarifies
language selection, uncertainty and embedded commands. Compare both on the
same example and model digest before drawing quality conclusions.
The [recorded comparison](evaluation/local/README.md#one-summary-example)
includes both actual Persian outputs. Both retained the dates, counts and
negation. The revision was one word longer.

#### Optional local Qwen examples

With Ollama running and the configured Qwen tag installed, run `make smoke`
to confirm the model digest. Then run the following from the project root.
These examples call the three handlers directly and require live inference.

```sh
uv run --offline --locked python - <<'PYTHON'
import asyncio
import json
from pathlib import Path

from skillroute.factory import create_llm_client
from skillroute.settings import Settings
from skillroute.text_skills import request_registry


async def main():
    client = create_llm_client(Settings())
    case = json.loads(Path("examples/summary.json").read_text(encoding="utf-8"))
    source = case["text"]
    query = case["instruction"] + " «" + source + "»"
    summary = request_registry(client, query)["summarizer"]
    print(await summary.execute({"text": source}))

    note = "Dear colleagues,\nPlease keep the gate open."
    translation = request_registry(client, "Translate into Persian: " + note)["translator"]
    print(await translation.execute({"text": note, "target_language": "fa"}))

    question = "چرا در زمستان روزها کوتاه‌تر می‌شوند؟"
    chat = request_registry(client, question)["general_chat"]
    print(await chat.execute({"message": question}))


asyncio.run(main())
PYTHON
```

### Calculator

Bind `Calculator(client)` from `skillroute.calculator` to the registry's
`calculator` key. Direct expressions and explicit percentages such as
`۱۵ درصد از ۲۴۰` or `15% of 240` run locally. For supported word problems,
the shared client extracts an unevaluated expression. The handler checks
numeric operands against the request and returns the tool's string unchanged.
An invalid expression or division by zero raises `CalculationError`.

The parser accepts decimal literals, parentheses, unary signs, `+ - * /`
and right-associative integer powers (`^` or `**`). It recognizes Persian
and Arabic digits, decimal and grouped thousands separators, `×` and `÷`.
Bare percentages and modulo are unsupported. Decimal arithmetic uses 50
significant digits. Limits are 512 input characters, 32 digits per literal,
16 nested parentheses, 64 operators, absolute exponent up to 32, and nonzero
magnitudes from 10⁻³⁰ to 10³⁰ inclusive.

To verify the tool offline, run the following command.

```sh
uv run --offline --locked python -c "from skillroute.arithmetic import calculate; print(calculate('۱۵ درصد از ۲۴۰'))"
```

## Evaluate routing

Run from the repository root with the frozen [evaluation data](evaluation/README.md).
Choose exactly one source. `--fixtures` (alias `--offline`) uses scripted
predictions and a fake encoder. Only `--live` calls the configured provider.

```sh
uv run agent evaluate --fixtures --strategy direct --split all
uv run agent evaluate --offline --strategy hybrid --split development
```

For an optional local development run, prepare the selected model and the
[encoder](#prepare-the-local-encoder) first. Use a fresh output filename.

```sh
uv run agent evaluate --live --strategy semantic --split development --output semantic-dev.json
```

Choose `direct`, `semantic` or `hybrid` and `all`, `development` or `holdout`.
Defaults are `direct` and `all`. Keep holdout cases for final evaluation.
Each invocation prints a single JSON report. The optional file contains the
same report and cannot overwrite a previous run. Fixture metrics test the
scorer only. Local live results remain ineligible for submission pending
REQ-06 verification. See the [scoring rules](evaluation/README.md#metrics)
for denominators and failure handling.

### Local development results

On 2026-12-18, the [frozen semantic routing run](evaluation/local/README.md#routing-only)
scored 12/15 overall, 7/8 in Persian and 1/4 on two-intent cases. Separate
[full-agent probes](evaluation/local/README.md#full-agent) completed 0/3
requests with thinking disabled. The default-settings follow-up executed
3/3, with 2/3 passing answer review. The chain repeated a translation.
The [local report](evaluation/local/README.md) records the settings, digest,
startup observations, failures, usage and exact repeat commands.

## Routing comparison and retrieval

`direct_baseline(query, packaged_manifests())` includes **all** compact skill
descriptions for evaluation only. `SemanticIndex.local(Settings())` builds an
in-memory passage and BM25 indexes once at application startup. Reuse them
across requests. All modes produce a routing context. In an async evaluation, call
`await context.route(client)` for a structured prediction of status, ordered
skill IDs and dependency. Score predictions separately. No handler runs.
Only the compact descriptions reach chat. Execution templates stay unloaded.

### Prepare the local encoder

The CPU encoder is [multilingual E5 small](https://huggingface.co/intfloat/multilingual-e5-small).
It runs independently of Ollama and Qwen. The first download requires about
135 MB for the [INT8 model](https://huggingface.co/Xenova/multilingual-e5-small/tree/main/onnx)
and [tokenizer](https://huggingface.co/Xenova/multilingual-e5-small/tree/main)
(118 MB and 17.1 MB respectively). Run these commands explicitly from the
project root after syncing. The default cache is
`~/.cache/skillroute/multilingual-e5-small`. Set `EMBEDDING_CACHE_DIR` to
override it or copy the same two files there for offline use.

```sh
cache=$(uv run --offline --locked python -c 'from skillroute.settings import Settings; print(Settings().embedding_cache_dir.expanduser())')
mkdir -p "$cache"
base=https://huggingface.co/Xenova/multilingual-e5-small/resolve/main
curl -fL "$base/tokenizer.json" -o "$cache/tokenizer.json"
curl -fL "$base/onnx/model_int8.onnx" -o "$cache/model_int8.onnx"
```

Missing or unusable files raise `EncoderUnavailable`. There is no automatic
download or direct-routing fallback. Offline tests inject a fake encoder and
mock the ONNX session. To inspect candidates locally without calling chat, run

```sh
uv run --offline --locked python - <<'PYTHON'
from skillroute.registry import packaged_manifests
from skillroute.retrieval import SemanticIndex, direct_baseline
from skillroute.settings import Settings

index = SemanticIndex.local(Settings())
query = "این عبارت را به انگلیسی ترجمه کن: آسمان صاف است."
print(direct_baseline(query, packaged_manifests()).trace)
for mode in ("semantic", "hybrid"):
    print(index.search(query, mode=mode).trace)
PYTHON
```

### Local retrieval benchmark

Run from the project root after preparing the two E5 files above. No hosted
key, Ollama server or chat model is needed. The command only reads local
artifacts and fails if the encoder is unavailable. Choose a new directory
for each run.

```sh
uv run agent benchmark --seed 42 --repeats 5 --output-dir benchmark-results
```

The [measured CSV](docs/benchmark/measurements.csv), [SVG chart](docs/benchmark/context.svg)
and [environment record](docs/benchmark/environment.json) come from one local
CPU run with those settings. The record includes model and tokenizer hashes,
dependency versions, seed and measurement limitations.

![Estimated full routing prompt tokens by catalog size and strategy](docs/benchmark/context.svg)

- The four real manifests are followed by a seeded shuffle of 96 bilingual
  combinations of document types and operations. Each larger catalog extends
  the smaller one. These distractors have no handlers or execution templates.
- All 15 rows use the same Persian development query (SR-11), benchmark
  template and compact description format. Direct includes every description.
  Semantic and hybrid retain up to three within the configured budget
  (600 estimated metadata tokens in the recorded run).
- Context counts estimate tokens by rounding UTF-8 bytes divided by two
  upward. The CSV measures metadata, fixed instructions, query and assembled
  prompt independently, so rounding can differ by one. The embedding
  tokenizer is E5's local `tokenizer.json`. Provider wrappers, response schema
  and generated tokens are excluded. There is no LLM inference or accuracy
  measurement here.
- `index_ms` measures one shared dense and BM25 build per size, shown in both
  bounded rows. Direct has no index. Loading the encoder and creating fixture
  manifests are outside the timer. After one warm-up per strategy, the first
  strategy rotates between trials. `retrieval_median_ms` times candidate
  selection including query encoding where applicable. `prompt_ready_median_ms`
  also includes final serialization. Both use a monotonic clock.
- Separate from the timed query, `candidate_recall` averages the fraction of
  distinct required skills retained for each of the 12 eligible frozen cases.
  The three no-skill cases are excluded. Direct has full coverage by construction
  and a blank `recall_at_3` because it does not rank or truncate candidates.

At 100 entries, direct used an estimated 6,562 metadata tokens and 6,891
whole-prompt tokens. Semantic used 194 and 523, and hybrid used 210 and 539.
Recall@3 was 75.00% for semantic and 95.83% for hybrid at that size.
The small query set, synthetic distractors and single machine limit these
observations. Timings vary with load. Use [routing evaluation](#evaluate-routing)
separately to assess model predictions.

### Semantic and hybrid modes

`RETRIEVAL_MODE=semantic` preserves the default. Set it to `hybrid` to
combine semantic and lexical ranks. The optional `mode` argument overrides
this setting for one search. Both modes use the same query windows, catalog
and metadata budget. Neither requires expected labels.

BM25 uses one document per skill containing both languages' descriptions,
keywords and examples. Tokenization applies Unicode NFKC, case folding,
Persian forms of Arabic kaf and yeh, ASCII digits and removal of Arabic
vowel marks and tatweel. Punctuation and half-spaces separate words. A short
English and Persian stop list removes common function words. Distinct query
terms contribute once. BM25 uses `k1=1.2`, `b=0.75` and positive IDF
`ln(1 + (N - df + 0.5) / (df + 0.5))`.

Hybrid retrieval sums `1 / (60 + rank)` over the two one-based rankings
before applying top K and the budget. The constant 60 limits the effect of
small rank differences. Each ID contributes once per list. Skills without
lexical hits receive only their semantic contribution. With zero lexical
hits the semantic order is unchanged. Ties use ascending skill ID.

`context.trace` reports the mode, selected IDs, one-based ranks before budget
filtering, semantic and lexical ranks when available, serialized metadata
bytes and estimated tokens. It excludes user content. For recall, compare
the actual retained candidates with labels independently of model predictions.
A correct guess outside the candidate set still counts as a retrieval miss.
See the [local benchmark](#local-retrieval-benchmark) for a measured comparison.

### Ranking and budget

- The encoder receives `passage: ` plus bilingual descriptions, keywords and
  examples, or `query: ` plus request text. It uses the packaged model's
  tokenizer with a 512-token limit, attention-masked mean pooling and L2
  normalization. For requests longer than 320 trimmed characters, encode
  the first and last 160 characters separately. Subtract each window's mean
  cosine similarity across the catalog and take the best score per skill.
  Break ties by ascending ID. The full original query goes to the classifier.
- `RETRIEVAL_TOP_K` defaults to 3, independent of the two-operation limit.
  `ROUTER_SKILL_TOKEN_BUDGET` defaults to 600. Pack complete entries in rank
  order, skipping entries that do not fit. If none fit, configuration fails.
- The budget uses a **token estimate** from a UTF-8 byte tokenizer proxy,
  rounding byte length divided by two upward. It counts the exact serialized
  JSON array including punctuation, IDs and both descriptions. There is no
  candidate-specific schema. The original query, fixed instructions and full
  assembled prompt have separate estimates. Provider wrappers and the fixed
  response schema are outside these estimates. Actual chat token counts may
  differ. The direct baseline is deliberately unbounded.

## LangGraph routing node

Build the routing-only graph with `build_routing_graph(client, retriever)`. Each invocation
runs `START → router → END`. The router retrieves bounded candidates internally,
sends compact metadata in the system instruction and passes the original query
unchanged as the user message. The evaluation baseline remains separate.

The discriminated response has one of three statuses.

- `ready` carries one or two steps with unique IDs. Each step has a candidate
  skill, typed arguments and either a verbatim literal or a reference to an
  earlier result. Python derives `single`, `parallel` or `sequential`.
- `clarification` asks for missing details or a narrower request, including
  mixed unsupported actions. It contains no executable steps.
- `unsupported` explains an unavailable action and contains no executable steps.

The shared client's retry limit covers malformed JSON, invalid dependencies,
unregistered or unretrieved skills, invalid arguments and invented excerpts.
Exhaustion raises `GenerationError` with sanitized attempt metadata. Retrieval
and configuration errors also propagate as technical failures. No tools or
skill handlers run. Only use the safe `trace` field for diagnostics. The
request-local state itself contains user text and validated source data.

### Execution graph

Build `skillroute.graph.build_graph(client, retriever)` once and call
`state = await graph.ainvoke({"query": query})` for each request. The graph
starts with the same router and keeps no checkpoints. Read `state["status"]`
and `state["output"]` for presentation. Each invocation has fresh `outcomes`
keyed by step ID.

Conditional edges select a registered skill or fallback. Clarifications and
unsupported requests return the router's message. For independent steps, LangGraph
dispatches two isolated `Send` inputs in one round, even for the same skill.
A reducer merges outcomes by step ID and rejects duplicate writes. The join
waits for both branches and sends their results to aggregation once. A failed
or timed-out branch leaves its sibling running. The overall status is `failed`
and the output includes any successful result. Check `outcome.timed_out` for
a timeout. A dependent step receives the exact first result or is skipped
when its prerequisite fails.

Aggregation makes no model calls. Independent pairs show both results in plan
order by default. Chains show the final result by default. Explicit requests
for both or just the last use mutually exclusive `return_both` and `return_last`
flags. Failures always show the outcome of each step.

`state["elapsed_ms"]` measures wall time from router entry through aggregation
or fallback. Each executed step has a separate `outcome.timing` with monotonic
`start_ns`, `end_ns` and `elapsed_ms`. Skipped steps have no timing. Provider
attempt durations remain separate. The offline barrier tests verify concurrent
dispatch. A local server may queue requests, so GPU overlap and speedups are
not guaranteed.

Run the offline execution tests with
`uv run --offline --locked pytest tests/integration/test_graph.py -v`.

### Optional local routing probe

Prepare the local encoder above and confirm the installed tag with `make smoke`.
The following synthetic Persian example explicitly contacts the local model.
It should produce a single translation step. An unexpected prediction is
useful for diagnosis and is not an accuracy measurement.

```sh
uv run --offline --locked python - <<'PYTHON'
import asyncio

from skillroute.factory import create_llm_client
from skillroute.retrieval import SemanticIndex
from skillroute.routing import build_routing_graph
from skillroute.settings import Settings

settings = Settings()
graph = build_routing_graph(create_llm_client(settings), SemanticIndex.local(settings))
query = "این جمله را به انگلیسی ترجمه کن: «باران روی سقف سفالی می‌بارد.»"
state = asyncio.run(graph.ainvoke({"query": query}))
print(state["trace"])
PYTHON
```

## Local model access

`Settings` reads environment variables and an optional local `.env` file.
Environment variables take precedence. Update any older provider overrides
using [.env.example](.env.example). Ollama needs no API key.

| Variable | Default | Meaning |
| --- | --- | --- |
| `LLM_PROVIDER` | `ollama` | Only built-in provider. No automatic fallback. |
| `LLM_MODEL` | `qwen4:latest` | Exact tag of an already installed local model. |
| `LLM_BASE_URL` | `http://127.0.0.1:11434` | Local server root, without `/api`. Compose sets its own URL. |
| `LLM_TIMEOUT_SECONDS` | 120 | Positive finite timeout per request. |
| `LLM_MAX_RETRIES` | 2 | Additional chat attempts, from 0 to 3. |
| `OLLAMA_THINK` | unset | Optional boolean for local experiments on supported models. Omit to use the server default. |

Inject the factory's async client for both text and Pydantic output. The
adapter uses non-streaming `POST /api/chat` and validates structured replies
locally. Transient errors and malformed completions share one retry limit
with exponential backoff. Each attempt retains elapsed milliseconds and
available token counts. Local reported cost is unknown. Use
`ScriptedLLMClient` for offline tests.

### Request accounting

Use one `RequestAccounting(settings)` per request and a distinct step ID for
each model call. Wrap the call with `await accounting.run(step_id, node, call)`
and read `accounting.snapshot()` after the steps finish. Each record retains
the original attempt. Cached input and reasoning tokens are already included
in the provider counts. Wall time is measured from request creation, so
overlapping calls do not inflate it.

The CLI trace and smoke command show provider-reported USD and a separate hypothetical
reference comparison. Local Ollama billing remains unknown. The comparison
does not measure electricity use. All three optional settings default to unset.

| Variable | Meaning |
| --- | --- |
| `REFERENCE_INPUT_USD_PER_MILLION` | Nonnegative decimal USD per million input tokens |
| `REFERENCE_OUTPUT_USD_PER_MILLION` | Nonnegative decimal USD per million output tokens |
| `REFERENCE_RATE_SOURCE` | Public rate label, defaults to `user-supplied` when rates are provided |

Each estimate requires both rates and both token counts. For example, 1,000
input tokens at $2 per million and 500 output tokens at $4 per million give
$0.004, even if a provider reports $0. Totals include retries once each.
Partial totals show the number of known attempts. N/A means no value was available.

### Optional live check

With a local Ollama server running and the exact local model already installed,
run this command from the project root after syncing dependencies.

```sh
uv run python -m skillroute.smoke --live
```

Without `--live` the command only displays help. The live check reads
`GET /api/tags`, prints the selected tag and digest, then tests a short
Persian text response and a schema-validated language code. It prints
attempt status, token counts, elapsed time, the short Persian greeting
when safe to display, and validated JSON. Exit code 0 indicates
both checks passed. For a missing tag, check `LLM_MODEL` against the local
inventory. For connection failures, check the server and `LLM_BASE_URL`.
The client never pulls a model.

The tested `qwen4:latest` digest is for local development. Ollama reported
[56,376,690,560 total parameters](evaluation/local/summary-serial.json),
exceeding the 35B limit. Free-tier acceptance remains unresolved. REQ-06
is unmet. Cloud support is optional future work. Retrieval uses a separate encoder.

## Testing

Run `uv sync --locked` once from the repository root, then use `make help`.
The Makefile uses `uv run --offline --locked` to avoid dependency downloads.
Plain `uv run --offline --locked pytest` skips live tests. Offline checks need
no credentials, model, Ollama server or environment file.

| Command | Scope |
| --- | --- |
| `make test-unit` | Package import, settings, scripted client and dataset checks |
| `make test-integration` | Ollama HTTP adapter and smoke command with mocked transport |
| `make test` | All offline tests |
| `make lint` | Ruff lint and formatting checks |
| `make typecheck` | Strict mypy checks |
| `make check` | Lint, type checking and all offline tests |
| `make coverage` | Offline statement coverage with missing lines in the terminal |
| `make smoke` | Quick live connection, digest and generation checks |
| `make test-live` | Only tests marked `live` against local Ollama |
| `make test-all` | Offline and live tests together |

Run a single mocked test or explicitly enable a single live test with pytest.

```sh
uv run --offline --locked pytest tests/integration/test_ollama.py::test_native_requests_and_usage
uv run --offline --locked pytest --live tests/live/test_model.py::test_persian_summary
```

Live tests use the settings above. No overrides are required if the defaults
match your running server and installed model. Run `make smoke` first to check
the tag and digest. A discovery error fails the live run. Check the server
and exact tag, then review the timeout if generation stalls. An
`invalid_output` failure means the response was missing or failed validation.
A semantic assertion failure means the generated content or classification
missed an expectation. These synthetic probes use a test-only schema and
do not measure production routing accuracy.

Build the installable wheel in `dist/` with `uv build --wheel`.

### Continuous integration

[GitHub Actions](.github/workflows/ci.yml) runs on pushes and pull requests
with read-only repository access. On Ubuntu with Python 3.12 and uv 0.9.9,
reproduce the Python checks from the project root as a non-root user.

```sh
uv sync --locked
make check
bash tests/wheel_smoke.sh
```

The wheel check installs locked production dependencies in a temporary
environment under `/tmp`, installs the built wheel and runs both help commands
outside the checkout. The wheel and image share `tests/installed_smoke.py`.
It verifies the installed entry point, four manifests and three prompt files,
then runs a Persian request through the graph with a scripted client and
fake encoder. The checks require no credentials, Ollama or model weights.
Dependency installation and image builds may need network access.

CI validates both Compose configurations using `config --quiet`. It builds
and runs help with only the base file. The Linux host-network override is
never activated for execution. To repeat the isolated runtime check locally
after building the same Compose project, run

```sh
docker compose --env-file /dev/null -f compose.yaml -p skillroute-ci build agent
docker compose --env-file /dev/null -f compose.yaml -p skillroute-ci run --rm -T agent chat --help
docker run --rm -i --pull=never --network none --entrypoint python \
  skillroute-ci-agent -I - < tests/installed_smoke.py
```

Live tests remain opt-in outside CI. Local checks do not verify GitHub event
delivery, hosted runner provisioning or action downloads.
