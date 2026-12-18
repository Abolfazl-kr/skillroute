"""One stateless CLI request per invocation."""

import asyncio
import json
import sys
from typing import Annotated, Any

import typer
from langsmith import tracing_context

from skillroute.embeddings import EncoderUnavailable
from skillroute.factory import create_llm_client
from skillroute.graph import build_graph
from skillroute.llm import GenerationError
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
