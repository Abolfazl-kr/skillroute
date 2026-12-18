"""One stateless CLI request per invocation."""

import asyncio
import json
import sys
from pathlib import Path
from typing import Annotated, Any

import typer
from langsmith import tracing_context

from skillroute.benchmark import run_benchmark
from skillroute.embeddings import EncoderUnavailable
from skillroute.evaluation import Split, Strategy, evaluate
from skillroute.factory import create_llm_client
from skillroute.graph import build_graph
from skillroute.llm import GenerationError
from skillroute.ollama import OllamaError
from skillroute.render import render_trace
from skillroute.retrieval import SemanticIndex
from skillroute.settings import Settings
from skillroute.tracing import RequestTrace

app = typer.Typer(
    add_completion=False, pretty_exceptions_enable=False, no_args_is_help=True
)


@app.callback()
def main() -> None:
    """Route one Persian or English request."""


@app.command()
def chat(
    prompt: Annotated[
        str | None, typer.Argument(help="Quoted request, or read stdin if omitted.")
    ] = None,
    trace: Annotated[
        bool, typer.Option("--trace", help="Include local request diagnostics.")
    ] = False,
    as_json: Annotated[
        bool, typer.Option("--json", help="Print a single JSON object.")
    ] = False,
) -> None:
    """Run one prompt with the configured provider and local encoder."""
    query = (
        prompt
        if prompt is not None
        else ("" if sys.stdin.isatty() else sys.stdin.read())
    )
    report = None
    decision = None
    code = 1
    status = "error"
    if not query.strip():
        output = "Provide a prompt or pipe text to stdin."
        code = 2
    else:
        try:
            settings = Settings()
            if trace:
                report = RequestTrace.create(settings)
            client = create_llm_client(settings)
            graph = build_graph(client, SemanticIndex.local(settings))
            # Keep raw graph state out of environment-enabled external traces.
            with tracing_context(enabled=False):
                state = asyncio.run(graph.ainvoke({"query": query}, context=report))
            decision = state["decision"]
            status, output = state["status"], state["output"]
            code = int(status == "failed")
        except EncoderUnavailable:
            output = "Local encoder unavailable. Check the encoder setup in README.md."
        except GenerationError as exc:
            output = f"Routing failed ({exc.attempts[-1].status})."
        except ValueError:
            output = "Invalid provider, model or retrieval configuration."
        except Exception:
            output = "Request failed."

    payload: dict[str, Any] = {"status": status, "output": output}
    if report:
        payload["trace"] = report.report(decision)
    if as_json:
        typer.echo(json.dumps(payload, ensure_ascii=False, default=str))
    else:
        typer.echo(output, err=status == "error")
        if report:
            render_trace(payload["trace"])
    if code:
        raise typer.Exit(code)


@app.command("evaluate")
def evaluate_command(
    fixtures: Annotated[
        bool,
        typer.Option(
            "--fixtures", "--offline", help="Replay synthetic predictions only."
        ),
    ] = False,
    live: Annotated[
        bool, typer.Option("--live", help="Use the configured provider for routing.")
    ] = False,
    strategy: Annotated[Strategy, typer.Option("--strategy")] = "direct",
    split: Annotated[Split, typer.Option("--split")] = "all",
    output: Annotated[
        Path | None,
        typer.Option(
            "--output",
            help="Save a new JSON report without overwriting existing files.",
        ),
    ] = None,
) -> None:
    """Evaluate routing from the repository root. Choose --fixtures or --live."""
    if fixtures == live:
        raise typer.BadParameter("Choose exactly one of --fixtures and --live.")
    if output is not None and output.exists():
        raise typer.BadParameter("Choose a new report path.")
    try:
        settings = Settings()
        client = create_llm_client(settings) if live else None
        with tracing_context(enabled=False):
            report = asyncio.run(evaluate(settings, strategy, split, client=client))
        text = json.dumps(report, ensure_ascii=False, indent=2, default=str)
        if output is not None:
            with output.open("x", encoding="utf-8") as file:
                file.write(text + "\n")
        typer.echo(text)
    except (ValueError, OllamaError, OSError, EncoderUnavailable) as exc:
        typer.echo(
            "Evaluation aborted. Check the frozen data, settings, "
            "model identity, encoder and output path.",
            err=True,
        )
        raise typer.Exit(1) from exc
    if live and report["failed_requests"]:
        raise typer.Exit(1)


@app.command()
def benchmark(
    output_dir: Annotated[
        Path, typer.Option("--output-dir", help="New results directory.")
    ] = Path("benchmark-results"),
    seed: Annotated[int, typer.Option("--seed")] = 42,
    repeats: Annotated[int, typer.Option("--repeats", min=1)] = 5,
) -> None:
    """Measure local retrieval and prompt sizes without calling a chat model."""
    if output_dir.exists():
        raise typer.BadParameter("Choose a new results directory.")
    try:
        run_benchmark(Settings(), output_dir, seed, repeats)
    except EncoderUnavailable as exc:
        typer.echo(
            "Local E5 unavailable. Prepare the encoder as described in README.md.",
            err=True,
        )
        raise typer.Exit(1) from exc
    except (OSError, ValueError) as exc:
        typer.echo(
            "Benchmark failed. Check dataset, retrieval budget and output path.",
            err=True,
        )
        raise typer.Exit(1) from exc
    typer.echo(f"Retrieval only. CSV, SVG and environment saved in {output_dir}.")
