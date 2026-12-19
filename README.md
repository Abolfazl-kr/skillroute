# SkillRoute

**A multilingual, multi-skill AI agent powered by LangGraph, semantic retrieval, and structured LLM orchestration.**

https://github.com/user-attachments/assets/08dc58d2-392a-4c49-b30e-633f6f326a8d

![Python](https://img.shields.io/badge/Python-3.12-blue)
![LangGraph](https://img.shields.io/badge/LangGraph-Orchestration-green)
![Tests](https://img.shields.io/badge/Offline%20Tests-299%20Passed-brightgreen)
![Coverage](https://img.shields.io/badge/Coverage-95%25-brightgreen)
![Docker](https://img.shields.io/badge/Docker-Ready-2496ED)
![Languages](https://img.shields.io/badge/Languages-English%20%7C%20Persian-orange)

## Overview

SkillRoute is a stateless AI agent that understands natural-language requests in Persian and English, identifies the relevant skills, and dynamically constructs an execution plan.

Instead of exposing every available skill to the language model, SkillRoute uses multilingual semantic retrieval to select relevant candidates within a configurable context budget.

The agent supports single-step execution, sequential workflows, and parallel execution of independent tasks through LangGraph.

## Key Features

- **Multilingual support:** Persian and English requests, including mixed-language inputs.
- **Intelligent skill routing:** Semantic retrieval using multilingual E5 embeddings.
- **Hybrid retrieval:** Dense semantic search combined with BM25 and Reciprocal Rank Fusion.
- **Dynamic orchestration:** Single, sequential, and parallel execution with LangGraph.
- **Structured decisions:** Pydantic-based schemas and execution-plan validation.
- **Deterministic arithmetic:** Restricted Python calculator with Decimal precision.
- **Context optimization:** Configurable candidate selection and metadata token budgets.
- **Local inference:** Ollama integration without requiring an external API key.
- **Observability:** Execution traces, token usage, latency, retries, and reference cost estimation.
- **Reproducible deployment:** Locked dependencies, automated setup, Docker Compose, and CI configuration.

## Supported Skills

| Skill | Description |
| --- | --- |
| Summarizer | Produces concise summaries while preserving essential facts and requested language. |
| Translator | Translates text while preserving meaning, formatting, and tone. |
| Calculator | Performs deterministic arithmetic and interprets supported mathematical word problems. |
| General Chat | Answers general questions in Persian or English. |

Skills can be combined dynamically within a single request.

## Architecture

```mermaid
flowchart TD
    U[User Request] --> E[Multilingual Embedding]
    E --> R[Semantic / Hybrid Retrieval]
    R --> B[Candidate Token Budget]
    B --> L[LLM Router]
    L --> V[Pydantic Plan Validation]
    V --> D{Execution Plan}
    D -->|Single| X[Skill Execution]
    D -->|Sequential| S[Dependent Execution]
    D -->|Parallel| P[Concurrent Execution]
    D -->|Clarification / Unsupported| F[Fallback]
    X --> A[Result Aggregation]
    S --> A
    P --> A
    A --> O[Final Response]
    F --> O
```

### Execution Modes

| Mode | Behavior |
| --- | --- |
| Single | Executes one selected skill. |
| Sequential | Passes the output of one skill directly to the next. |
| Parallel | Executes independent skills concurrently and aggregates their results in request order. |

LangGraph manages execution dependencies, state transitions, dispatch, and result aggregation.

Each request maintains isolated state. No conversation history or persistent workflow state is required.

## Technology Stack

| Component | Technology |
| --- | --- |
| Language | Python 3.12 |
| Agent orchestration | LangGraph |
| Schema validation | Pydantic |
| LLM inference | Ollama |
| Embedding model | Multilingual E5 Small |
| Embedding runtime | ONNX Runtime |
| Lexical retrieval | BM25 |
| Rank fusion | Reciprocal Rank Fusion |
| HTTP client | HTTPX |
| CLI | Rich |
| Dependency management | uv |
| Testing | pytest |
| Code quality | Ruff, mypy |
| Deployment | Docker, Docker Compose |
| CI | GitHub Actions |

## Getting Started

### Prerequisites

- Python 3.12
- Git and Make
- [uv](https://docs.astral.sh/uv/)
- [Ollama](https://ollama.com/)
- Docker and Docker Compose (optional)

### 1. Clone the repository

```bash
git clone https://github.com/Abolfazl-kr/skillroute.git
cd skillroute
```

### 2. Prepare the Python environment

```bash
uv python install 3.12
uv sync --locked
```

### 3. Start Ollama

Install Ollama using the official installation instructions for your operating system.

On Linux:

```bash
curl -fsSL https://ollama.com/install.sh | sh
```

Verify the local service:

```bash
curl http://127.0.0.1:11434/api/version
ollama list
```

### 4. Set up the models

```bash
make setup-models
```

The automated setup prepares the locked Python environment, verifies the configured chat model, and downloads the required multilingual embedding assets.

If the models are already installed:

```bash
make setup
```

The recorded evaluation uses a local `qwen4:latest` model. Reproducing those results requires the same model identity and configuration, documented in the evaluation reports.

### 5. Verify the installation

```bash
uv run agent --help
uv run python -m skillroute.smoke --live
```

### 6. Run your first request

```bash
uv run agent chat "۱۵ درصد از ۲۴۰ را حساب کن"
```

Expected result:

```text
36
```

## Usage Examples

### Summarization

```bash
uv run agent chat \
  "Summarize in one sentence: Rain delayed play until noon, but the match resumed at one."
```

### Translation

```bash
uv run agent chat \
  'Translate "A new day" into Persian.'
```

### Persian Arithmetic

```bash
uv run agent chat \
  "از ۳۲۰ مهره، ۳۵ درصد آبی است. چند مهره آبی داریم؟"
```

### General Question

```bash
uv run agent chat \
  "چرا بعد از باران بوی خاک بیشتر می‌شود؟"
```

### Sequential Workflow

```bash
uv run agent chat \
  'Summarize in English, then translate the summary into Persian: "A cracked rail closed the line Monday. Repairs finished Wednesday."'
```

### Parallel Workflow

```bash
uv run agent chat \
  'Calculate 7 * 6 and separately translate "سلام" into English.'
```

### Structured JSON Output

```bash
uv run agent chat --json "Calculate 9 * 8"
```

### Execution Trace

```bash
uv run agent chat --trace \
  "۱۵ درصد از ۲۴۰ چقدر است؟"
```

### Standard Input

```bash
printf '%s' 'Translate "A new day" into Persian.' \
  | uv run agent chat
```

## Semantic Routing

SkillRoute separates skill discovery from skill execution.

Each skill is represented by a lightweight manifest containing bilingual descriptions, keywords, and examples.

The retrieval pipeline consists of:

1. Multilingual query embedding.
2. Candidate similarity scoring.
3. Optional BM25 lexical retrieval.
4. Reciprocal Rank Fusion in hybrid mode.
5. Candidate selection within the configured metadata budget.
6. Structured routing and execution-plan validation.

Only selected skill descriptions are included in the routing prompt. Execution-specific prompts are loaded when their corresponding skills are invoked.

This design reduces routing context growth as the skill catalog expands.

### Retrieval Strategies

| Strategy | Description |
| --- | --- |
| Direct | Includes the complete skill catalog as a baseline. |
| Semantic | Selects relevant candidates using multilingual embeddings. |
| Hybrid | Combines semantic and lexical rankings. |

The default configuration uses semantic retrieval with three candidates and a 600-token estimated metadata budget.

## Scalability Benchmark

The retrieval benchmark evaluates context growth across synthetic catalogs containing between 4 and 100 skill descriptions.

### Estimated Skill Metadata Tokens

| Catalog Size | Direct | Semantic | Hybrid |
| ---: | ---: | ---: | ---: |
| 4 | 372 | 259 | 259 |
| 10 | 743 | 198 | 227 |
| 20 | 1,397 | 211 | 239 |
| 50 | 3,353 | 205 | 211 |
| 100 | 6,562 | 194 | 210 |

At 100 catalog entries:

- Semantic retrieval reduces estimated metadata tokens by approximately **97%** compared with direct inclusion.
- Hybrid retrieval achieves **95.83% Recall@3**.
- Candidate metadata remains bounded as the catalog grows.

The benchmark uses synthetic catalog expansion and measures retrieval independently of LLM generation.

Reproduce the benchmark:

```bash
uv run agent benchmark \
  --seed 42 \
  --repeats 5 \
  --output-dir benchmark-results
```

Detailed measurements and charts are available in [docs/benchmark](docs/benchmark/).

## Evaluation

The routing evaluation uses a frozen dataset of 15 Persian and English requests covering individual skills, multi-skill requests, clarification, and unsupported operations.

### Measured Local Routing Results

| Metric | Result |
| --- | ---: |
| Exact routing accuracy | 80% |
| Persian routing accuracy | 87.5% |
| Holdout accuracy | 88.89% |
| Candidate Recall@3 | 100% |
| Evaluation cases | 15 |
| Completed model calls | 15 |
| Technical failures during routing evaluation | 0 |

Routing evaluation measures classification and plan selection independently of full-agent execution.

The full evaluation artifacts, model configuration, individual predictions, and reproduction commands are available in [evaluation/local](evaluation/local/).

### Run the Evaluation

Offline scorer verification:

```bash
uv run agent evaluate \
  --offline \
  --strategy semantic \
  --split all
```

Live semantic routing evaluation:

```bash
uv run agent evaluate \
  --live \
  --strategy semantic \
  --split all
```

Live hybrid evaluation:

```bash
uv run agent evaluate \
  --live \
  --strategy hybrid \
  --split all
```

## Prompt Engineering

SkillRoute uses separate prompts for routing and skill execution.

The routing prompt focuses on:

- Intent identification.
- Relevant skill selection.
- Structured argument extraction.
- Dependency detection.
- Clarification and unsupported-request handling.

Individual skill prompts focus on task-specific behavior, including language selection, source isolation, factual preservation, and output formatting.

The summarization prompt was evaluated through a controlled comparison using the same model and generation settings.

Prompt versions and measured observations are available in [docs/prompts](docs/prompts/) and [evaluation/local](evaluation/local/).

## Observability

SkillRoute provides request-level execution traces through the `--trace` option.

Available trace information includes:

- Retrieved skill candidates and rankings.
- Validated execution plans.
- Execution mode and dependencies.
- Per-node execution duration.
- Model attempts and retries.
- Input and output token usage.
- Calculator tool calls.
- Reference cost estimates.

Reference cost estimation uses configurable input and output token rates:

```text
Estimated Cost =
    (Input Tokens × Input Rate
    + Output Tokens × Output Rate)
    / 1,000,000
```

Reference pricing is separate from actual provider billing.

## Configuration

Configuration is managed through environment variables and an optional `.env` file.

```bash
cp .env.example .env
```

| Variable | Default |
| --- | --- |
| `LLM_PROVIDER` | `ollama` |
| `LLM_MODEL` | `qwen4:latest` |
| `LLM_BASE_URL` | `http://127.0.0.1:11434` |
| `LLM_TIMEOUT_SECONDS` | `120` |
| `LLM_MAX_RETRIES` | `2` |
| `RETRIEVAL_MODE` | `semantic` |
| `RETRIEVAL_TOP_K` | `3` |
| `ROUTER_SKILL_TOKEN_BUDGET` | `600` |
| `EMBEDDING_CACHE_DIR` | `~/.cache/skillroute/multilingual-e5-small` |

Switch to hybrid retrieval:

```bash
RETRIEVAL_MODE=hybrid uv run agent chat \
  "Translate this sentence into Persian: The sky is clear."
```

Model weights and embedding assets are stored outside the Git repository.

## Docker

SkillRoute provides a multi-stage Docker image with locked production dependencies and a non-root runtime.

### Build

```bash
docker compose build agent
```

### Verify

```bash
docker compose run --rm -T agent --help
```

### Run with Docker Desktop

With Ollama running on the host and the container embedding cache prepared:

```bash
docker compose run --rm -T agent chat \
  "۱۵ درصد از ۲۴۰ را حساب کن"
```

### Run on Native Linux

```bash
docker compose \
  -f compose.yaml \
  -f compose.linux.yaml \
  run --rm -T agent chat \
  "۱۵ درصد از ۲۴۰ را حساب کن"
```

The Linux override connects the container to the host Ollama service through host networking.

The Docker workflow uses a persistent embedding volume and keeps the chat model on the host.

## Testing and Code Quality

The project includes deterministic unit tests, integration tests, live model tests, and end-to-end execution tests.

### Offline Test Results

| Metric | Result |
| --- | ---: |
| Total passed tests | 299 |
| Unit tests | 174 |
| Integration tests | 125 |
| Code coverage | 95% |
| Ruff lint | Passed |
| Ruff formatting | Passed |
| Strict mypy | Passed |

### Run Quality Checks

```bash
make check
```

### Run Tests

```bash
make test-unit
make test-integration
make test
```

### Generate Coverage

```bash
make coverage
```

### Run Live Tests

With the configured Ollama model and embedding assets available:

```bash
make test-live
```

### Verify the Installed Package

```bash
bash tests/wheel_smoke.sh
```

Offline tests use controlled dependencies and do not require live LLM inference.

The GitHub Actions configuration includes automated quality checks, offline tests, and container verification.

## Project Structure

```text
skillroute/
├── src/
│   └── skillroute/
│       ├── catalog/
│       ├── routing.py
│       ├── registry.py
│       ├── retrieval.py
│       ├── embeddings.py
│       ├── calculator.py
│       ├── arithmetic.py
│       ├── text_skills.py
│       ├── settings.py
│       └── factory.py
├── tests/
│   ├── unit/
│   ├── integration/
│   └── live/
├── evaluation/
│   ├── cases.json
│   └── local/
├── examples/
├── docs/
│   ├── benchmark/
│   ├── prompts/
│   └── spec.md
├── .github/
│   └── workflows/
├── Dockerfile
├── compose.yaml
├── compose.linux.yaml
├── Makefile
├── pyproject.toml
├── uv.lock
├── .env.example
└── README.md
```

## Extending SkillRoute

The skill registry separates skill metadata, typed inputs, execution handlers, and task-specific prompts.

To introduce a new skill:

1. Define its bilingual skill manifest.
2. Define its structured input contract.
3. Implement its execution handler.
4. Register the handler and associated prompt.
5. Add routing and execution tests.

The retrieval layer allows the catalog to expand without including every skill description in every routing request.

## Technical Documentation

- [Project Specification](docs/spec.md)
- [Evaluation Results and Reproduction](evaluation/local/)
- [Retrieval Benchmarks](docs/benchmark/)
- [Prompt Versions](docs/prompts/)
- [Release and Requirement Verification](docs/release-audit.md)
- [Development Assistance Disclosure](docs/ai-usage.md)

SkillRoute is designed as a modular foundation for multilingual AI agents, combining semantic skill discovery, structured planning, deterministic tools, and graph-based execution.
