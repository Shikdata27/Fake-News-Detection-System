"""Small stand-ins for the claim index and the NLI model, so logic tests need neither."""
from __future__ import annotations

from fakenews.retrieval.index import Hit
from fakenews.service.pipeline import Verifier


def hit(claim, verdict="false", score=0.93, url=None, rating=None):
    return Hit(score, claim, rating or verdict.title(), verdict, "checker.example",
               url or f"https://checker.example/{abs(hash(claim))}", "en", "2024-01-01")


class FakeIndex:
    """Returns the same neighbours for every query: similarity says nothing about agreement."""

    def __init__(self, *hits):
        self.hits = list(hits)
        self.meta = hits

    def warmup(self):
        pass

    def search_many(self, queries, k=3, min_score=0.0):
        return [[h for h in self.hits if h.score >= min_score][:k] for _ in queries]


class FakeScorer:
    """`rules`: list of (premise_substring, claim, entailment, contradiction); else neutral."""

    def __init__(self, *rules, available=True):
        self.rules, self.available = rules, available
        self.calls: list[tuple[str, str]] = []

    def score(self, pairs):
        out = []
        for premise, hypothesis in pairs:
            self.calls.append((premise, hypothesis))
            match = next(((e, c) for text, claim, e, c in self.rules
                          if text in premise and claim == hypothesis), None)
            out.append(match or (0.02, 0.02))
        return out


def verifier(hits, scorer):
    return Verifier(index=FakeIndex(*hits), model_file=None, scorer=scorer)
