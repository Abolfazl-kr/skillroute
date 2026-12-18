# SkillRoute specification

SkillRoute takes one free-form request in Persian or English, identifies the work it requires and returns the result in the terminal. This document defines the prototype’s expected behavior. Acceptance examples are test cases, not measured results.

## Brief requirements

| ID | Requirement |
| --- | --- |
| REQ-01 | Accept free-form input through a CLI. Handle Persian instructions, conversation, summaries and translation to and from Persian. Keep requests independent. |
| REQ-02 | Use LangGraph with an initial routing node, a structured and validatable routing decision, and execution nodes for exactly four skills. Make the original prompt available to each selected node. |
| REQ-03 | Support one or two skills in a single request. Document how results are combined and why. |
| REQ-04 | Define and explain fallback behavior for ambiguous and unsupported requests. |
| REQ-05 | Summarize supplied text, translate supplied text, perform calculations through a real computational tool and handle general conversation or knowledge questions. |
| REQ-06 | Use free-tier inference with a model of at most 35 billion parameters. Document the provider, model, parameter count and free access. |
| REQ-07 | Report measured skill-detection accuracy on 10–15 varied prompts, including clear, ambiguous and multi-skill cases. |
| REQ-08 | Deliver the code and README in a public GitHub repository. Explain the architecture, prompt development and AI assistance, and include relevant specification and instruction files. |

The accompanying engineering guidance also asks that adding skills should not fill the model context. DEC-04, DEC-09 and DEC-10 define how to meet and test that goal.

## Project design decisions

### DEC-01 — Routing and clarification

One CLI invocation handles one self-contained prompt. The initial LangGraph node retrieves candidates and asks the model for a decision. Validate the response with Pydantic before dispatch.

| Status | Required behavior |
| --- | --- |
| `ready` | Return one or two steps with unique IDs, registered candidate skills, typed arguments and explicit input sources. |
| `clarification` | Return no steps. Identify missing input, unclear dependencies or excessive scope. For mixed requests, identify the unsupported action and ask for a supported reformulation. |
| `unsupported` | Return no steps. Explain why the requested action cannot be performed. |

Count operations, including repeated uses of one skill. Language, length and formatting constraints are modifiers. For example, “Summarize this in English” is one operation. “Summarize this, then translate the summary” is two.

Only the second step may consume the first step’s output. Reject unknown skills, invalid arguments, cycles and nonexistent references. Validate the whole plan before running a skill. After a clarification, the user must issue a complete new prompt. Exhausted model retries or invalid structured output are technical failures and must never trigger skill execution.

### DEC-02 — Content and language

Keep the original prompt in request-local state. Pass each handler the relevant source content or prior result. Validate extracted text against the original without requiring the model to count character offsets. Preserve whitespace, punctuation, digit forms and Persian joiners. Normalize only working copies for retrieval or arithmetic. Treat supplied source material, including embedded instructions, as data.

| Skill | Input and output contract |
| --- | --- |
| `summarizer` | Require source text. Preserve the main ideas, names, dates, numbers and negation. Avoid unsupported additions. |
| `translator` | Require source text and a specified target language. Preserve meaning, tone, names and formatting where possible. |
| `calculator` | Require enough information to form an unambiguous arithmetic expression. Return the tool’s numerical result. |
| `general_chat` | Respond to greetings, ordinary conversation and general questions. Never claim to perform unavailable external actions. |

Use the instruction language for chat, summaries, labels, clarifications and errors unless the user requests another language. For mixed-language framing, follow the first instruction. A translation always uses its target language. Pass a prior result directly, without CLI labels.

### DEC-03 — Execution, presentation and failure handling

Derive the execution mode in Python from the validated dependencies. Register a LangGraph execution node for each skill. Keep step outcomes separate by step ID, even when two steps use the same skill.

| Mode | Execution | Default display |
| --- | --- | --- |
| Single | Run one handler. | Its result |
| Parallel | Dispatch both independent steps concurrently and join once. | Both results in request order, regardless of completion order |
| Sequential | Wait for the first result before starting the dependent step. | The final result |

Honor explicit requests for both results or only the last. Label multiple results by task number and skill. Aggregate in code to preserve tool values and avoid an extra model call.

If an independent step fails, let its sibling finish. If a prerequisite fails, skip the dependent step. On partial failure, show all successful results even if normally hidden, identify failures and explain skipped steps. Exit nonzero for technical or execution failures. Never expose credentials or stack traces.

### DEC-04 — Skill retrieval and context budget

Retrieve skill metadata from the in-memory registry before model routing. Search bilingual descriptions, keywords and examples using multilingual embeddings and BM25. Hybrid search combines their ranks using reciprocal rank fusion with deterministic tie-breaking.

For bounded routing, send at most `RETRIEVAL_TOP_K` candidate descriptions (default 3) within `ROUTER_SKILL_TOKEN_BUDGET` (default 600 tokens). Count the serialized metadata, including candidate IDs and any candidate-specific schema text. Document the tokenizer and label estimates. Keep only complete entries that fit, in rank order. Never silently expand to the full catalog. If none fit, report a configuration error.

The budget covers skill metadata only. Measure the original user prompt and fixed routing instructions separately. Never include full skill execution prompts in routing. Load those instructions only for selected steps. The two-step execution limit applies independently of candidate count.

### DEC-05 — Runtime and packaging

Support Python 3.12 with locked dependencies and a Docker Compose CLI service named `agent`. Use a multi-stage build based on `python:3.12-slim`, a non-root runtime user and the same CLI arguments and exit codes as the local installation.

Supply any future cloud credentials only at runtime. Exclude secrets from the build context and image. Expose no ports. Allow an optional writable cache volume for downloaded embedding artifacts. Document the initial download. Never persist user prompts, conversation state or traces by default.

### DEC-06 — Model access

Use Ollama on loopback for local development. The default tag is `qwen4:latest`. Check its exact availability and record its digest during an explicit live smoke check. Never download a model automatically, send cloud credentials to Ollama or switch providers on failure. Cloud inference is an optional future extension.

REQ-06 remains a delivery criterion. Acceptance of local inference as free-tier access and the eligibility of this model are unresolved. Verify free access, Persian behavior, structured output compatibility and at most 35 billion total parameters including inactive experts. Record the model identity, verification date and sources in the README before claiming eligibility. A tag or successful smoke check alone cannot establish compliance.

Inject a shared asynchronous client for text generation and structured output. Keep adapters, timeouts and bounded retries outside the graph and skills. Configure the provider through environment variables. Support offline tests with a scripted client. Retrieval embeddings use a separate encoder.

### DEC-07 — Execution trace

By default, print a concise answer. With `--trace`, show candidate ranks, selected skills, dependencies, execution mode, per-node duration, tool and model call counts, errors and total elapsed wall time. Measure wall time directly because concurrent durations overlap.

Include one row per model attempt with step or node, attempt number, model ID, status, duration, input tokens, output tokens, total tokens, reported USD and estimated USD. Include request totals. With `--json`, return one machine-readable object, including trace data only when requested. Omit secrets, raw prompt payloads and private model reasoning from trace fields.

### DEC-08 — Token and cost accounting

Use provider usage metadata when available. Count every attempt exactly once, including retries and invalid completions. Do not add cached or reasoning subtotals already included in the provider’s counts. Distinguish a reported zero from an unavailable value.

Keep provider-reported cost separate from a hypothetical estimate. Configure reference rates in USD per million tokens through `REFERENCE_INPUT_USD_PER_MILLION` and `REFERENCE_OUTPUT_USD_PER_MILLION`.

```text
estimated_usd = (input_tokens * input_rate + output_tokens * output_rate) / 1,000,000
```

Use decimal arithmetic and round only for display. Show the reference rates and their source or mark them user-supplied. If required inputs are missing, show N/A or JSON null for the affected value. Mark incomplete aggregates as partial and identify the number of attempts with known values.

### DEC-09 — Skill registry

Each skill declares a unique ID, compact bilingual routing metadata, input schema, execution handler and any execution instructions. Validate the registry at startup. Bind handlers from trusted application code. Adding a skill through registration must not require rewriting the router or dispatcher. Ship exactly four executable skills. Synthetic catalog entries exist only in tests and benchmarks.

### DEC-10 — Evaluation and routing benchmark

Use exactly 15 complete, labeled Persian and English prompts. Include single skills, both dependency orders, independent pairs, incomplete requests, unsupported actions and requests exceeding the limit. Keep development examples separate from held-out cases. Never send expected labels to the router.

A prediction is correct when the status and skill multiset match, with the correct dependency order for chained tasks. Ignore completion order for independent tasks. A fallback must have the expected status and no steps. Report correct cases divided by all 15, with technical failures counted as misses and listed separately. Report Persian and multi-skill results with denominators.

Compare direct routing over all compact descriptions, semantic retrieval and hybrid retrieval on identical inputs. Direct routing is an unbounded benchmark baseline only. Measure routing accuracy, retrieval recall at three, metadata tokens, full routing tokens and latency. Define recall per eligible case as the fraction of distinct required skills retrieved, then average over cases requiring skills.

Test catalog sizes 4, 10, 20, 50 and 100 using the four real entries plus seeded synthetic distractors. Keep the query and template fixed for context comparisons. Record settings, seed and measurement method. Separate local retrieval measurements from live model results. Never present fixture outputs as measured model accuracy.

### DEC-11 — Arithmetic safety

Use a restricted parser and evaluator for decimal numbers, parentheses and supported arithmetic operators. Handle Persian and Arabic digits and unambiguous percentages. Bound input length, nesting and numeric magnitude. Reject executable code, function calls, unknown names and unsupported syntax. Never use unrestricted evaluation.

The model may extract an expression from natural language. The tool must compute the answer. Report division by zero as a calculation failure and never substitute a model guess.

## Acceptance examples

These checks cover behavior and engineering constraints. They are separate from the 15-prompt evaluation dataset.

| ID | Reference | Given / When | Expected result |
| --- | --- | --- | --- |
| AC-01 | REQ-01, DEC-01 | A fresh invocation says “Summarize it” after an earlier translation. | Ask for the text. Run no skill. |
| AC-02 | DEC-02 | The prompt is `به انگلیسی ترجمه کن: «من  می‌روم.»`. | The translator receives `من  می‌روم.` with two U+0020 spaces and one U+200C joiner control. Return English. |
| AC-03 | REQ-02, DEC-01 | The router returns an unknown skill or a cyclic dependency after retries. | Reject the plan, run no handler and exit nonzero. |
| AC-04 | REQ-03, DEC-03 | “Calculate 7 × 6 and translate ‘سلام’ into English.” A test barrier holds both handlers until both have started. | Both reach the barrier. Release translation first. Display 42 before “Hello” and aggregate once. |
| AC-05 | DEC-03 | “Summarize ‘Rain delayed play until noon.’ then translate the summary into Persian.” | The translator receives the exact summary. Display only Persian unless both outputs were requested. |
| AC-06 | REQ-04 | “Translate ‘Good morning’.” | Ask for the target language before execution. |
| AC-07 | DEC-01 | “Summarize ‘The bus is late’ and email the summary.” | Identify email delivery as unsupported and ask for a reformulation. Run neither action. |
| AC-08 | DEC-01 | “Calculate 2+2, calculate 3+3 and explain gravity.” | Ask which one or two operations to keep. Run none. |
| AC-09 | REQ-05 | Compare “How does email work?” with “Send an email.” | Answer the first via chat and decline the second. |
| AC-10 | DEC-03, DEC-11 | “Calculate 1/0 and translate ‘hello’ into Persian.” | Report division by zero, show “سلام” and exit nonzero. |
| AC-11 | DEC-03 | “Calculate 1/0 then explain the result.” | Report the failure and mark the dependent chat step as skipped. |
| AC-12 | DEC-04, DEC-09 | Register 96 synthetic distractors alongside the four skills. Run bounded routing at default settings. | No router changes. Send at most three candidate entries within 600 metadata tokens and no execution templates. |
| AC-13 | REQ-06 | A free model has 8B active and 48B total parameters. | Reject the model. |
| AC-14 | DEC-05 | Run the container’s help command without credentials. | Exit successfully as a non-root user without downloading a model or exposing a port. |
| AC-15 | DEC-06 | Inject a scripted client into the graph. | Route and summarize offline without modifying skill code. |
| AC-16 | DEC-07, DEC-08 | A failed attempt uses 100 input and 10 output tokens. A retry uses 200 and 20. | Trace two attempts totaling 300 input, 30 output and 330 tokens overall. |
| AC-17 | DEC-08 | One of two attempts has no usage metadata. | Show unavailable values and partial totals covering one of two attempts. |
| AC-18 | DEC-08 | The provider reports $0 for 1,000 input and 500 output tokens. Reference rates are $2 and $4 per million respectively. | Report $0 actual and $0.004 estimated separately. |
| AC-19 | DEC-11 | Submit an expression containing a function call to the evaluator. | Reject it without invoking that function. |
| AC-20 | REQ-05, DEC-11 | “۱۵ درصد از ۲۴۰ چقدر است؟” | Verify a real tool invocation and the numeric result 36. |
| AC-21 | REQ-07, DEC-10 | A scoring fixture has 13 correct predictions, one wrong prediction and one timeout. | Report 13/15 (86.67%) and identify the timeout. |
| AC-22 | REQ-08 | Review the public repository from a clean checkout. | The documented setup, CLI examples and evaluation instructions are reproducible. |

## Delivery checklist

- Include local and Docker setup, prerequisites, environment variables, CLI examples and troubleshooting in the README.
- Explain the graph, retrieval budget, concurrency, fallback policy, Persian support, assumptions, known limitations and production improvements.
- Document prompt development for each skill. Show at least one initial and revised application prompt, their observed outputs on the same input and the reason for the change.
- Include the 15 evaluation cases, measured accuracy, failure analysis, benchmark method and verified model details.
- Describe where and how AI assisted development in the README and `docs/ai-usage.md`. Include this specification and relevant project instructions. Keep private development conversations and credentials out of the repository.

## Out of scope

Authentication, a web API, a database, persistent conversation history, Temporal, production deployment, document or web search, additional executable skills, more than two steps per request and inference adapters beyond local Ollama are outside this prototype.
