"""In-memory BM25 over one bilingual search document per skill."""

import math
import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Mapping

_VARIANTS = str.maketrans("كيى٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "کیی01234567890123456789", "ـ")
_MARKS = re.compile(r"[\u064b-\u065f\u0670]")
_WORDS = re.compile(r"[^\W_]+")
_STOP_WORDS = frozenset(
    "a an the and or of to in is are this that please".split()
    + "می را و یا از به در با کن است".split()
)
_K1 = 1.2
_B = 0.75


def tokenize(text: str) -> list[str]:
    normalized = unicodedata.normalize("NFKC", text).casefold().translate(_VARIANTS)
    words = _WORDS.findall(_MARKS.sub("", normalized))
    return [word for word in words if word not in _STOP_WORDS]


class BM25Index:
    def __init__(self, documents: Mapping[str, str]) -> None:
        counts = {key: Counter(tokenize(text)) for key, text in documents.items()}
        frequencies: Counter[str] = Counter()
        for terms in counts.values():
            frequencies.update(terms.keys())

        self._postings: dict[str, list[tuple[str, float]]] = defaultdict(list)
        size = len(counts)
        if not size:
            return
        average = sum(terms.total() for terms in counts.values()) / size
        for key, terms in counts.items():
            if not terms:
                continue
            penalty = _K1 * (1 - _B + _B * terms.total() / average)
            for term, frequency in terms.items():
                df = frequencies[term]
                idf = math.log1p((size - df + 0.5) / (df + 0.5))
                weight = idf * frequency * (_K1 + 1) / (frequency + penalty)
                self._postings[term].append((key, weight))

    def rank(self, query: str) -> list[str]:
        scores: dict[str, float] = defaultdict(float)
        for term in sorted(set(tokenize(query))):
            for key, weight in self._postings.get(term, ()):
                scores[key] += weight
        return sorted(scores, key=lambda key: (-scores[key], key))
