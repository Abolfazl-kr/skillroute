"""Rich diagnostics for wide and narrow terminals."""

import os
from decimal import Decimal
from typing import Any

from rich import box
from rich.console import Console
from rich.table import Table


def _value(value: object) -> str:
    if value is None:
        return "N/A"
    return format(value, "f") if isinstance(value, Decimal) else str(value)


def render_trace(trace: dict[str, Any]) -> None:
    console = Console(
        markup=False,
        highlight=False,
        force_terminal=False if "NO_COLOR" in os.environ else None,
    )
    console.print(
        f"Provider {trace['provider']} | Model {_value(trace['model'])} | "
        f"Mode {_value(trace['mode'])}"
    )
    retrieval = trace["retrieval"]
    if retrieval:
        console.print(
            f"Retrieval {retrieval['mode']} | "
            f"Metadata {retrieval['metadata_bytes']} bytes "
            f"(~{retrieval['metadata_tokens_estimate']} tokens)"
        )
        for rank in retrieval["candidates"]:
            console.print(
                f"#{rank['rank']} {rank['skill_id']} "
                f"semantic={rank['semantic_rank'] or '-'} "
                f"lexical={rank['lexical_rank'] or '-'}"
            )
    for step in trace["steps"]:
        console.print(
            f"{step['id']} {step['skill']} depends on {step['depends_on'] or '-'}"
        )

    wide = console.width >= 115
    table = Table(box=box.SIMPLE, show_lines=not wide, padding=(0, 1))
    headers = (
        "Step / node",
        "#",
        "Model",
        "Status",
        "ms",
        "In",
        "Out",
        "Total",
        "Reported USD",
        "Reference USD",
    )
    for title in headers if wide else ("Step / node", "Attempt and usage"):
        table.add_column(title, overflow="fold")
    for row in trace["rows"]:
        step = row["step_id"]
        name = f"{step} / {row['node']}" if step else row["node"]
        attempt = row["attempt"]
        duration = "-" if row["duration_ms"] is None else f"{row['duration_ms']:.3f}"
        usage = [
            _value(row[key]) if attempt else "-"
            for key in (
                "input_tokens",
                "output_tokens",
                "total_tokens",
                "reported_usd",
                "estimated_usd",
            )
        ]
        status = row["status"]
        if row.get("error_code"):
            status += f" ({row['error_code']})"
        if wide:
            table.add_row(
                name,
                str(attempt or "-"),
                row["model"] or "-",
                status,
                duration,
                *usage,
            )
        else:
            detail = f"{status} {duration} ms"
            if attempt:
                detail = f"#{attempt} {row['model']} {detail}"
                detail += f"\nTokens in/out/total {usage[0]}/{usage[1]}/{usage[2]}"
                detail += f"\nReported USD {usage[3]}\nReference USD {usage[4]}"
            else:
                detail += " | model/usage/USD -"
            table.add_row(name, detail)
    console.print(table)
    console.print(
        f"Wall {trace['elapsed_ms']:.3f} ms | Model calls {trace['model_calls']} | "
        f"Attempts {trace['attempts']} | Math calls {trace['math_calls']}"
    )
    rates = trace["rates"]
    console.print(
        "Hypothetical reference estimate (USD per million tokens) "
        f"in={_value(rates['input_usd_per_million'])} "
        f"out={_value(rates['output_usd_per_million'])} "
        f"source={_value(rates['source'])}"
    )
    console.print("Totals")
    for key, total in trace["totals"].items():
        partial = (
            f" (partial {total['known_attempts']}/{trace['attempts']})"
            if total["partial"]
            else ""
        )
        label = (
            key.replace("_", " ")
            .replace("usd", "USD")
            .replace("estimated", "reference estimate")
        )
        console.print(f"{label} {_value(total['value'])}{partial}")
