import pytest

from skillroute.lexical import BM25Index, tokenize
from skillroute.registry import packaged_manifests
from skillroute.retrieval import reciprocal_rank_fusion


@pytest.mark.parametrize(
    ("left", "right"),
    [
        ("چَـكِيده", "چکیده"),
        ("انگليسى", "انگلیسی"),
        ("گفت‌وگو ١٢٣", "گفت وگو ۱۲۳"),
        ("TRANSLATE, Please!", "translate please"),
    ],
)
def test_normalized_variants(left: str, right: str) -> None:
    assert tokenize(left) == tokenize(right)
    assert BM25Index({"a": left}).rank(right) == ["a"]


def test_bm25_term_frequency_length_and_ties() -> None:
    index = BM25Index(
        {
            "long": "translate " + "extra " * 50,
            "b": "translate",
            "a": "TRANSLATE",
            "repeated": "translate translate",
            "unrelated": "weather",
        }
    )
    expected = ["repeated", "a", "b", "long"]
    assert index.rank("translate") == expected
    assert index.rank("translate TRANSLATE translate") == expected
    assert index.rank("unknown") == []
    assert BM25Index({"empty": "..."}).rank("test") == []


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("لب مطلب را بگو", "summarizer"),
        ("How do you say", "translator"),
        ("معادل انگليسي", "translator"),
    ],
)
def test_implicit_metadata_matches(query: str, expected: str) -> None:
    index = BM25Index({m.routing.id: m.search_text() for m in packaged_manifests()})
    assert index.rank(query)[0] == expected


def test_rrf_duplicates_missing_and_tied_ranks() -> None:
    assert reciprocal_rank_fusion(["c", "b", "a"], ["a", "b"]) == ["a", "b", "c"]
    assert reciprocal_rank_fusion(["b", "a"], ["a", "b"]) == ["a", "b"]
    assert reciprocal_rank_fusion(["b", "b", "a"], ["a", "b", "a"]) == ["a", "b"]
    assert reciprocal_rank_fusion(["b", "a"], []) == ["b", "a"]
    assert reciprocal_rank_fusion([], []) == []
