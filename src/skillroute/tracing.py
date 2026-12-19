"""Per-invocation diagnostics. Only explicit metadata fields leave the graph."""

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from decimal import Decimal
from time import perf_counter
from typing import Any

from pydantic import BaseModel

from skillroute.accounting import RequestAccounting
from skillroute.arithmetic import calculate
from skillroute.llm import LLMClient, Result
from skillroute.plans import Decision, PreviousResult, Ready
from skillroute.retrieval import RoutingContext
from skillroute.routing import Retriever
from skillroute.settings import Settings


@dataclass(frozen=True)
class Row:
    node: str
    step_id: str | None
    status: str
    duration_ms: float | None
    attempt: int | None = None
    model: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    reported_usd: Decimal | None = None
    estimated_usd: Decimal | None = None
    error_code: str | None = None


@dataclass
class RequestTrace:
    account: RequestAccounting
    provider: str
    model: str | None
    retrieval: dict[str, object] = field(default_factory=dict)
    stages: list[Row] = field(default_factory=list)

    @classmethod
    def create(cls, settings: Settings) -> "RequestTrace":
        return cls(
            RequestAccounting(settings), settings.llm_provider, settings.llm_model
        )

    @contextmanager
    def stage(self, node: str, step_id: str | None = None) -> Iterator[None]:
        start = perf_counter()
        status = "success"
        try:
            yield
        except Exception:
            status = "failed"
            raise
        finally:
            self.stages.append(
                Row(node, step_id, status, (perf_counter() - start) * 1000)
            )

    def math(self, step_id: str, expression: str) -> str:
        with self.stage("math", step_id):
            return calculate(expression)

    def report(self, decision: Decision | None) -> dict[str, Any]:
        snapshot = self.account.snapshot()
        steps = [
            {
                "id": step.id,
                "skill": step.skill,
                "depends_on": step.source.step_id
                if isinstance(step.source, PreviousResult)
                else None,
            }
            for step in (decision.steps if decision else ())
        ]
        rows = []
        for record in snapshot.records:
            a = record.attempt
            rows.append(
                Row(
                    record.node,
                    record.step_id,
                    a.status,
                    a.duration_ms,
                    a.number,
                    a.model,
                    a.usage.input_tokens,
                    a.usage.output_tokens,
                    a.usage.total_tokens,
                    a.reported_usd,
                    record.estimated_usd,
                )
            )
        skipped = [
            Row(step.skill, step.id, "skipped", None)
            for step in (decision.steps if decision else ())
            if not any(row.step_id == step.id for row in self.stages)
        ]
        return {
            "provider": self.provider,
            "model": self.model,
            "mode": decision.mode if isinstance(decision, Ready) else None,
            "steps": steps,
            "retrieval": self.retrieval,
            "elapsed_ms": snapshot.elapsed_ms,
            "model_calls": sum(row.attempt == 1 for row in rows),
            "attempts": len(rows),
            "math_calls": sum(row.node == "math" for row in self.stages),
            "rows": [asdict(row) for row in [*rows, *self.stages, *skipped]],
            "rates": asdict(snapshot.rates),
            "totals": {
                key: asdict(getattr(snapshot, key))
                for key in (
                    "input_tokens",
                    "output_tokens",
                    "total_tokens",
                    "reported_usd",
                    "estimated_usd",
                )
            },
        }


@dataclass(frozen=True)
class TracedRetriever:
    retriever: Retriever
    trace: RequestTrace

    def search(self, query: str) -> RoutingContext:
        with self.trace.stage("retrieval"):
            context = self.retriever.search(query)
            self.trace.retrieval = context.trace
            return context


@dataclass(frozen=True)
class TracedClient:
    client: LLMClient
    trace: RequestTrace
    step_id: str
    node: str

    async def text(self, prompt: str, *, system: str | None = None) -> Result[str]:
        return await self.trace.account.run(
            self.step_id, self.node, self.client.text(prompt, system=system)
        )

    async def structured[T: BaseModel](
        self,
        prompt: str,
        schema: type[T],
        *,
        system: str | None = None,
        validation_context: object = None,
    ) -> Result[T]:
        return await self.trace.account.run(
            self.step_id,
            self.node,
            self.client.structured(
                prompt, schema, system=system, validation_context=validation_context
            ),
        )
