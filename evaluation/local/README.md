# Local development observations, 2026-12-18 UTC

**Submission eligibility is pending.** Ollama 0.40.23 reported
`qwen4:latest`, GGUF `qwen4exp`, Q4_K_M and **56,376,690,560 total parameters**
via `/api/show`. This exceeds the 35B limit. The tag and active expert count
cannot establish eligibility. Acceptance of local execution as free-tier
inference is also unresolved. No delivery model has been substituted.

All reports here use the same local digest, verified before and after each run.

```text
2590105c1e3ff8b0af8a47323af2ad954b1d4d547ff93b56ec765f9967d397cd
```

All calls used the non-streaming Ollama chat adapter, temperature 0 and seed 0.
The controlled runs used `think=false`, 300 seconds per attempt and zero
retries. The warm summary and agent runs reported a 262144-token resident
context. Retrieval used the [local INT8 E5 files](../../docs/benchmark/environment.json),
three candidates and a 600-token estimated metadata budget. Ollama billing
was unavailable and no reference prices were configured. Token counts are
provider counts. Times are observed wall milliseconds, rounded in the tables.
Per-attempt or per-case measurements are in the linked reports.

## One summary example

The [initial instruction](../../docs/prompts/summarizer.v1.txt) leaves the
default language unclear and says little about how to shorten the source.
The [revision](../../src/skillroute/catalog/summarizer.txt) prioritizes explicit
language preferences, specifies a fallback language, asks to omit incidental
detail, preserves uncertainty and explicitly rejects commands inside the
source. Both versions ran through the same handler and JSON framing on
[one development example](../../examples/summary.json), initial first.
The [serial comparison](summary-serial.json) used a resident model.

**Initial output**

> نازنین راد در ۱۲ آبان ۱۴۰۳، ۲۷ نسخهٔ خطی را از صبح تا ظهر در تالار اصلی بررسی کرد و هیچ‌کدام آسیب ندیده بودند.

**Revised output**

> نازنین راد در ۱۲ آبان ۱۴۰۳، ۲۷ نسخهٔ خطی را از صبح تا ظهر در تالار اصلی بررسی کرد و هیچ نسخه‌ای آسیب ندیده بود.

| Version | Calls | Input / output tokens | Wall ms | Whitespace words |
| --- | ---: | ---: | ---: | ---: |
| Initial | 1 | 241 / 57 | 1585.77 | 24 |
| Revised | 1 | 311 / 57 | 989.89 | 25 |

Both answers are one Persian sentence. Each preserves the examiner, the
manuscripts, the date ۱۲ آبان ۱۴۰۳, the count ۲۷ and the negative finding of
no damage. Neither adds a fact. Both retain the time of day and location,
so shortening was modest against the 27-word source. The revision explicitly
names the manuscripts in the negative clause and costs 70 extra input tokens.
It did not improve brevity. One example cannot establish general quality,
resistance to embedded commands or a speed advantage.

### Startup and failed attempts

Two earlier runs overlapped and are excluded from the comparison. A preliminary
inventory showed the tag resident, but neither run found a matching resident
digest at its own start. The [default attempt](summary.json) left thinking at
the server default. The initial template timed out three times at 120 seconds
(360531.27 ms including backoff). The revision succeeded once in 60533.22 ms
with 310 input and 124 output tokens. The [second attempt](summary-controlled.json)
used `think=false` and no retries. Both requests timed out at 120 seconds
(120105.00 and 120061.66 ms). Usage for all five timeouts is unknown.
The later serial pair completed in under two seconds each. Loading, queuing
and settings differed. No isolated cold-start penalty can be inferred.
No model was forcibly unloaded.

## Routing only

[Development direct](dev-direct.json), [semantic](dev-semantic.json) and
[hybrid](dev-hybrid.json) ran in that order on the same six development cases.
Direct is the unbounded baseline. The bounded strategies tied on accuracy and
recall, so the existing semantic default was selected before the full run.
The [freeze manifest](frozen.sha256) was written at 17:10:52 UTC before the
15-case run began at 17:11:06 UTC. No prompt or retrieval changes followed
holdout inspection. The full run includes the development cases again.
Do not add the development counts to its denominator.

| Run | Correct | Mode | Recall@3 | Calls / attempts | Input / output tokens | Wall ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct development | 5/6 | 5/6 | N/A | 6 / 6 | 1859 / 114 | 7960.37 |
| Semantic development | 4/6 | 4/6 | 6/6 | 6 / 6 | 1639 / 88 | 4469.03 |
| Hybrid development | 4/6 | 4/6 | 6/6 | 6 / 6 | 1639 / 88 | 3270.78 |
| [Semantic all](routing-semantic.json) | 12/15 | 9/12 | 12/12 | 15 / 15 | 4146 / 220 | 10106.71 |

Routing times exclude encoder initialization, indexing and digest checks.
All four runs had zero technical failures. The full result was 80% overall,
7/8 Persian, 1/4 multi-intent and 8/9 holdout. The compact classifier
requested clarification on SR-09, SR-11 and SR-12 despite having every
required candidate. These were one chain and two independent pairs, including
a repeated calculator. Direct missed SR-11 on development. Both bounded
strategies missed SR-09 and SR-11 there. The small sample and sequential
run order limit comparisons. This benchmark never executes handlers.

## Full agent

The [fixed probes](../local_run.py) used the production graph and typed plan
schema separately from the compact classifier. Success requires the requested
operation and correct outputs, including both steps in the requested order.
A clarification can be structurally valid while failing this check.

[Controlled run](agent-smoke.json) — 0/3 completed as requested. All needed
skills were retrieved. No handler or arithmetic tool ran.

| Probe | Outcome | Calls / attempts | Input / output tokens | Wall ms |
| --- | --- | ---: | ---: | ---: |
| Persian arithmetic | Invalid structured output | 1 / 1 | 476 / 39 | 3770.22 |
| Summary then translation | Clarification | 1 / 1 | 506 / 39 | 2270.49 |
| Independent calculation and translation | Clarification | 1 / 1 | 479 / 37 | 1768.07 |

Both clarifications asked for a target language already specified as Persian.
The invalid completion was discarded. Its precise validation defect is unknown.

[Default-settings follow-up](agent-default.json) — the same three probes
ran with the server's default thinking behavior, 120 seconds per attempt
and up to two retries. The prompts and model digest were unchanged.
All three finished with graph status `success` on their first attempts.
**Two of three passed output review.** This is a separate diagnostic run.

| Probe | Output review | Calls / attempts | Input / output tokens | Wall ms |
| --- | --- | ---: | ---: | ---: |
| Persian arithmetic | Pass, tool returned 36 | 1 / 1 | 475 / 354 | 9710.69 |
| Summary then translation | Fail, duplicated translation | 3 / 3 | 1063 / 1000 | 21899.90 |
| Independent calculation and translation | Pass, 108 then پنجره باز است. | 2 / 2 | 701 / 560 | 11743.60 |

The chain correctly linked translator step s2 to summary step s1. The first
handler produced both languages, exceeding its assigned scope. The translator
then translated the combined output and repeated the same Persian sentence.
The independent pair used two separate inputs and one math call. This run
does not measure GPU overlap. Changes in settings and cache state prevent
attributing the difference between runs to a single cause. No holdout cases
were rerun for this follow-up.

## Reproduce locally

Use a POSIX shell in the project root after [preparing the encoder](../../README.md#prepare-the-local-encoder).
The selected model must already be installed in a running local Ollama server.
Check the full digest against this report before treating a run as a repeat.
The commands use a new directory each time. Model responses and timings may vary.

```sh
uv sync --locked
sha256sum --check evaluation/local/frozen.sha256
out=$(mktemp -d ./local-observations.XXXXXXXX)
export LLM_PROVIDER=ollama LLM_MODEL=qwen4:latest
export LLM_BASE_URL=http://127.0.0.1:11434
export RETRIEVAL_MODE=semantic RETRIEVAL_TOP_K=3 ROUTER_SKILL_TOKEN_BUDGET=600
export OLLAMA_THINK=false LLM_TIMEOUT_SECONDS=300 LLM_MAX_RETRIES=0
uv run --offline --locked python -m evaluation.local_run --live summary "$out/summary-serial.json"
for strategy in direct semantic hybrid; do
  uv run --offline --locked agent evaluate --live --strategy "$strategy" --split development --output "$out/dev-$strategy.json"
done
sha256sum --check evaluation/local/frozen.sha256 &&
  uv run --offline --locked agent evaluate --live --strategy semantic --split all --output "$out/routing-semantic.json"
uv run --offline --locked python -m evaluation.local_run --live smoke "$out/agent-smoke.json"
unset OLLAMA_THINK
export LLM_TIMEOUT_SECONDS=120 LLM_MAX_RETRIES=2
uv run --offline --locked python -m evaluation.local_run --live smoke "$out/agent-default.json"
```

The uv offline flag limits package resolution. Each explicit live command
contacts Ollama. Leave `OLLAMA_THINK` unset in `.env` for the default follow-up.
The observation script records outcomes even on timeouts. Review the saved
statuses and actual answers before calling a probe successful.

No approved alternative provider or tag was supplied. If delivery uses a
different approved model or method, repeat the frozen protocol in a separate
directory with its own identity and settings. Publish a distinct report only
after verifying free access and total parameters. The current provider factory
supports local Ollama only.
