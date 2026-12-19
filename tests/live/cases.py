"""Public synthetic scenarios. Only the query enters the router."""

import re
from dataclasses import dataclass

from skillroute.plans import Decision, Ready
from skillroute.retrieval import RRF_K, RoutingContext, SemanticIndex, _unit_vectors

from .support import Probe, assert_persian, check_translation

NEWS = (
    "موزهٔ شهر از شنبه برای بازسازی سالن اصلی تعطیل شد. "
    "کارگران روز یکشنبه رنگ‌آمیزی را تمام کردند. "
    "مدیر موزه اعلام کرد که موزه روز سه‌شنبه دوباره باز می‌شود."
)
APPLE = "The red apple is on the table."
QUESTION = "پایتخت ژاپن کدام شهر است؟"
SUMMARY = f"زمان بازگشایی را در یک جملهٔ کوتاه فارسی خلاصه کن: «{NEWS}»"
TRANSLATION = f"این جمله را به فارسی ترجمه کن: «{APPLE}»"
CALC = "۱۵ درصد از ۲۴۰ را حساب کن"
MATH = "calculator"
CHAT = "general_chat"
SUM = "summarizer"
TR = "translator"


@dataclass(frozen=True)
class Case:
    name: str
    query: str
    skills: tuple[str, ...] = ()
    mode: str | None = "single"
    status: str = "ready"
    target: str | None = None


CASES = [
    Case("math", CALC, (MATH,)),
    Case("translate", TRANSLATION, (TR,), target="fa"),
    Case("summary", SUMMARY, (SUM,)),
    Case("knowledge", QUESTION, (CHAT,)),
    Case(
        "summary-chat",
        SUMMARY + " جداگانه پاسخ بده: " + QUESTION,
        (SUM, CHAT),
        "parallel",
    ),
    Case(
        "math-translate",
        f"Calculate 18 * 6 and separately translate '{APPLE}' into Persian.",
        (MATH, TR),
        "parallel",
        target="fa",
    ),
    Case(
        "summary-first",
        "Summarize in English: 'The park was closed on Monday. "
        "Workers cleaned the paths. The park reopened on Friday.' "
        "Then translate the summary into Persian.",
        (SUM, TR),
        "sequential",
        target="fa",
    ),
    Case(
        "translation-first",
        "Translate 'پارک روز دوشنبه بسته شد. "
        "کارگران مسیرها را تمیز کردند. پارک روز جمعه باز شد.' into English "
        "then summarize the translation in English.",
        (TR, SUM),
        "sequential",
        target="en",
    ),
    Case(
        "twice",
        "Calculate 17 * 4 and separately calculate 63 / 7.",
        (MATH, MATH),
        "parallel",
    ),
    Case(
        "no-target",
        "Translate 'The bridge is open.'",
        mode=None,
        status="clarification",
    ),
    Case(
        "unsupported",
        "Send a text message to my dentist.",
        mode=None,
        status="unsupported",
    ),
    Case(
        "over-limit",
        "Calculate 5+6, translate 'snow' into Persian and explain why ice floats.",
        mode=None,
        status="clarification",
    ),
]


class RankedSearch:
    """Observe the real index. Recompute scores for these short probes only."""

    def __init__(self, index: SemanticIndex, probe: Probe, case: Case) -> None:
        self.index = index
        self.probe = probe
        self.case = case
        self.probe.data["expected"] = {
            "status": case.status,
            "skills": case.skills,
            "mode": case.mode,
            "target": case.target,
        }

    def search(self, query: str) -> RoutingContext:
        self.probe.phase = "retrieval"
        context = self.index.search(query)
        assert len(query.strip()) <= 320
        vector = _unit_vectors(self.index._encoder, ["query: " + query.strip()])
        similarities = (self.index._passages @ vector.T).ravel()
        scores = {
            entry.id: float(score)
            for entry, score in zip(
                self.index._entries, similarities - similarities.mean(), strict=True
            )
        }
        hybrid = context.mode == "hybrid" and self.index._lexical.rank(query.strip())
        self.probe.data["scores"] = {
            r.skill_id: {
                "centered_cosine": scores[r.skill_id],
                "ranking_score": sum(
                    1 / (RRF_K + k)
                    for k in (r.semantic_rank, r.lexical_rank)
                    if k is not None
                )
                if hybrid
                else scores[r.skill_id],
            }
            for r in context.ranks
        }
        missing = set(self.case.skills) - self.probe.data["scores"].keys()
        self.probe.data["missing_candidates"] = sorted(missing)
        if not missing:
            self.probe.phase = "routing"
        return context


def check_plan(probe: Probe, case: Case, decision: Decision) -> None:
    probe.decision = decision
    skills = tuple(s.skill for s in decision.steps)
    mode = decision.mode if isinstance(decision, Ready) else None
    probe.data["actual"] = {"status": decision.status, "skills": skills, "mode": mode}
    assert not probe.data["missing_candidates"]
    probe.phase = "routing"
    assert decision.status == case.status
    assert skills == case.skills
    assert mode == case.mode
    if isinstance(decision, Ready):
        if case.target:
            target = decision.steps[skills.index(TR)].arguments.target_language
            assert target
            accepted = {
                "fa": {"persian", "farsi", "fa", "فارسی", "fa-ir"},
                "en": {"english", "en", "انگلیسی", "en-us", "en-gb"},
            }
            assert target.strip().lower() in accepted[case.target]
    else:
        assert decision.message.strip()


def check_answer(probe: Probe, case: Case, i: int, answer: str) -> None:
    probe.data["checking_skill"] = case.skills[i]
    probe.data["checking_step"] = i + 1
    assert answer.strip()
    if case.mode == "sequential":
        if case.name == "summary-first" and i == 1:
            assert_persian(answer)
            assert "پارک" in answer and "جمعه" in answer
            assert re.search("باز|گشوده|گشایش یافت", answer)
            assert not re.search("[A-Za-z]", answer)
        else:
            assert all(w in answer.lower() for w in ("park", "friday", "open"))
            assert not re.search("[آ-ی]", answer)
            if case.name == "translation-first" and i == 0:
                assert "monday" in answer.lower() and "clean" in answer.lower()
        if case.skills[i] == SUM:
            # Neither chain specifies a word cap. Require compression of the
            # actual English source, including consolidation of multiple sentences.
            source = probe.sources[i]
            probe.data["summary_source_words"] = len(source.split())
            assert len(answer.split()) < len(source.split())
            boundaries = r"[.!?]+\s+"
            if re.search(boundaries, source.strip()):
                assert len(re.findall(boundaries, answer.strip())) < len(
                    re.findall(boundaries, source.strip())
                )
        return
    match case.skills[i]:
        case "calculator":
            expected = {"math": ["36"], "twice": ["68", "9"], "math-translate": ["108"]}
            assert answer == expected[case.name][i]
        case "translator":
            check_translation(answer, probe)
        case "summarizer":
            assert_persian(answer)
            # A short sentence about one event in a three-sentence bulletin.
            probe.data["summary_word_limit"] = len(NEWS.split()) // 2
            assert len(answer.split()) <= probe.data["summary_word_limit"]
            assert not re.search(r"[.!؟?]\s+", answer.strip())
            assert re.search(r"سه[‌ -]*شنبه", answer)
            assert re.search("باز|گشوده|گشایش یافت", answer)
            assert "توکیو" not in answer
        case "general_chat":
            assert_persian(answer)
            assert "توکیو" in answer
        case _:
            raise AssertionError("Unexpected skill")
