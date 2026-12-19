"""Test-only diagnostics. Never persist provider envelopes or message text."""

import json
import re
from typing import Any

from skillroute.llm import Attempt
from skillroute.ollama import OllamaClient
from skillroute.plans import Decision, RoutingDecision
from skillroute.settings import Settings
from skillroute.tracing import RequestTrace, TracedClient


def identifier(value: object) -> str:
    if isinstance(value, str) and re.fullmatch(r"[a-zA-Z0-9_-]{1,48}", value):
        return value
    return "<invalid>"


def safe_step(step: dict[str, Any]) -> dict[str, Any]:
    # Do not copy nested arguments, raw source, messages or extra fields.
    result: dict[str, Any] = {key: identifier(step.get(key)) for key in ("id", "skill")}
    source = step.get("source")
    if isinstance(source, dict):
        result["source"] = {"kind": identifier(source.get("kind"))}
        if "step_id" in source:
            result["source"]["step_id"] = identifier(source["step_id"])
    args = step.get("arguments")
    if isinstance(args, dict) and isinstance(args.get("target_language"), str):
        result["target_language"] = args["target_language"][:24]
    return result


class Probe:
    def __init__(self, settings: Settings, category: str) -> None:
        self.settings = settings
        self.sources: list[str] = []
        self.trace = RequestTrace.create(settings)
        self.decision: Decision | None = None
        self.phase = "discovery"
        self.category = category
        self.data: dict[str, Any] = {
            "category": category,
            "server_host": settings.llm_base_url.host,
            "server_port": settings.llm_base_url.port,
            "settings": settings.model_dump(
                mode="json",
                include={
                    "llm_provider",
                    "llm_model",
                    "llm_timeout_seconds",
                    "llm_max_retries",
                    "ollama_think",
                    "retrieval_mode",
                    "retrieval_top_k",
                    "router_skill_token_budget",
                },
            ),
            "validation": None,
            "responses": [],
        }

    def observe(self, body: dict[str, Any], attempt: Attempt, text: str | None) -> None:
        # Keep only public synthetic decision fields, even on rejected attempts.
        if self.category == "end_to_end" and "format" not in body:
            payload = json.loads(body["messages"][-1]["content"])
            if "source" in payload:
                self.sources.append(payload["source"])
        if "format" in body:
            self.data["structured"] = True
        elif text:
            self.data.setdefault("text_metrics", []).append(
                {
                    "words": len(text.split()),
                    "latin_letters": len(re.findall("[A-Za-z]", text)),
                    "persian_script_letters": len(re.findall("[آ-ی]", text)),
                }
            )
        if not text or "format" not in body:
            return
        try:
            obj = json.loads(text)
        except ValueError:
            self.data["responses"].append({"invalid_json": True})
            return
        if not isinstance(obj, dict):
            self.data["responses"].append({"invalid_object": True})
            return
        route: dict[str, Any] = {}
        if obj.get("status") in ("ready", "clarification", "unsupported"):
            route["status"] = obj["status"]
        for flag in ("dependent", "return_last", "return_both"):
            if isinstance(obj.get(flag), bool):
                route[flag] = obj[flag]
        if isinstance(obj.get("skills"), list):
            route["skills"] = [identifier(name) for name in obj["skills"][:2]]
        if isinstance(obj.get("steps"), list):
            route["steps"] = [
                safe_step(step) for step in obj["steps"][:2] if isinstance(step, dict)
            ]
        if body["format"] == RoutingDecision.model_json_schema():
            self.data["router_response"] = route
        if "skills" in route:
            self.data["actual"] = route
        self.data["responses"].append({"attempt": attempt.number, **route})

    def expect(self, skills: list[str], dependent: bool = False) -> None:
        self.phase = "classification"
        self.data["expected"] = {
            "status": "ready" if skills else "clarification",
            "skills": skills,
            "dependent": dependent,
        }

    def tracked(self, client: OllamaClient, node: str) -> TracedClient:
        self.phase = self.category
        return TracedClient(client, self.trace, "s1", node)

    def report(self) -> dict[str, Any]:
        trace = self.trace.report(self.decision)
        if trace["rates"]["source"]:
            trace["rates"]["source"] = "configured"
        if self.category == "model" and self.data.get("actual"):
            actual = self.data["actual"]
            skills = actual.get("skills", [])
            if isinstance(skills, list):
                trace["mode"] = (
                    "sequential"
                    if actual.get("dependent")
                    else "parallel"
                    if len(skills) == 2
                    else "single"
                    if skills
                    else None
                )
                trace["steps"] = [
                    {
                        "skill": s,
                        "id": str(i),
                        "depends_on": "1"
                        if i == 2 and actual.get("dependent")
                        else None,
                    }
                    for i, s in enumerate(skills, 1)
                ]
        if self.category == "skill_execution" and "selected_skills" in self.data:
            trace["mode"] = "single"
            trace["steps"] = [
                {
                    "id": "s1",
                    "skill": self.data["selected_skills"][0],
                    "depends_on": None,
                }
            ]
        if self.data.get("structured"):
            attempts = [r for r in trace["rows"] if r["attempt"]]
            if self.decision is not None:
                self.data["validation"] = True
            elif attempts and attempts[-1]["status"] in {"success", "invalid_output"}:
                self.data["validation"] = attempts[-1]["status"] == "success"
        return {**self.data, "trace": trace}


def assert_persian(text: str) -> None:
    letters = [c for c in text if c.isalpha()]
    assert len(letters) >= 3
    assert sum("\u0600" <= c <= "\u06ff" for c in letters) > len(letters) / 2


def check_translation(text: str, probe: Probe) -> None:
    # Ignore punctuation and Markdown. Flag extra Latin text separately.
    probe.data["translation_diagnostics"] = {
        "latin_words": len(re.findall("[A-Za-z]+", text)),
        "nonempty_lines": sum(bool(line.strip()) for line in text.splitlines()),
        "extra_material": bool(re.search(r"[A-Za-z]|توضیح|تلفظ|آوانویسی|ترجمه", text))
        or len(text.split()) > 12,
    }
    assert_persian(text)
    assert "سیب" in text and "میز" in text
    assert "قرمز" in text or "سرخ" in text
    assert "روی" in text or "بر " in text
    assert not probe.data["translation_diagnostics"]["extra_material"]
