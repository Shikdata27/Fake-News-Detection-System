"""Evidence validation: does the user's text say the same thing as the fact-checked claim?

Embedding similarity (retrieval) measures *topic*: "hot water kills the virus" and "hot water does
not kill the virus" are near neighbours. A multilingual natural-language-inference (NLI) model is
used as a second step to tell agreement, contradiction and mere relatedness apart.

Rule (chosen on the `dev` split of research/trust_eval_cases.tsv, see research/08_trust_eval.py):
    same      some sentence or clause of the user's text entails the claim (>= T_ENTAIL)
              and no full sentence contradicts it (in either direction)
    opposite  a full sentence contradicts the claim, and nothing entails it
    unclear   entailment and contradiction both present
    related   neither
    unverified  the model could not be loaded: nothing may be asserted

The sentence-level veto matters: clause splitting turns "It is not true that X" into "X".
The scores are model outputs, not probabilities that anything is true.
"""
from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass

MODEL_NAME = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"   # MIT licence
MODEL_REVISION = "8adb042d524ecd5c26d3e3ba0e3fbcf7e2d0864c"
T_ENTAIL = 0.50
T_CONTRA = 0.50
MAX_TOKENS = 192
RETRY_SECONDS = 60    # after a failed load, wait this long before trying again

log = logging.getLogger(__name__)


@dataclass
class Stance:
    label: str                  # same | opposite | unclear | related | unverified
    entailment: float | None = None
    contradiction: float | None = None


class NliScorer:
    """Lazy wrapper around the NLI model. `score` returns (entailment, contradiction) per pair."""

    def __init__(self, model_name: str = MODEL_NAME, revision: str | None = MODEL_REVISION):
        self.model_name, self.revision = model_name, revision
        self._tok = self._model = None
        self._failed_at: float | None = None
        self._score_error = False
        self._lock = threading.Lock()   # fast tokenizers are not safe under concurrent use

    def _load(self) -> bool:
        waiting = (self._failed_at is not None
                   and time.monotonic() - self._failed_at < RETRY_SECONDS)
        if self._model is None and not waiting:
            try:
                from transformers import AutoModelForSequenceClassification, AutoTokenizer

                self._tok = AutoTokenizer.from_pretrained(self.model_name, revision=self.revision)
                model = AutoModelForSequenceClassification.from_pretrained(
                    self.model_name, revision=self.revision)
                labels = {v.lower(): int(k) for k, v in model.config.id2label.items()}
                self._e, self._c = labels["entailment"], labels["contradiction"]
                # weights ship as float16, which is ~10x slower on CPU
                self._model = model.float().eval()   # assigned last: it marks "loaded"
                self._failed_at = None
            except Exception:   # missing extra, no network, corrupt cache: fail closed
                log.exception("Could not load the NLI model %s", self.model_name)
                self._failed_at = time.monotonic()
        return self._model is not None

    @property
    def available(self) -> bool:
        if self._model is not None:   # no lock: a long scoring run must not block health checks
            return True
        with self._lock:
            return self._load()

    @property
    def healthy(self) -> bool:
        """Loaded, and the latest scoring run did not fail."""
        return self.available and not self._score_error

    def score(self, pairs: list[tuple[str, str]]) -> list[tuple[float, float]]:
        """`pairs` are (premise, hypothesis)."""
        import torch

        out: list[tuple[float, float]] = []
        with self._lock:
            if not self._load():
                raise RuntimeError("NLI model not available")
            try:
                for i in range(0, len(pairs), 16):
                    premises, hypotheses = zip(*pairs[i:i + 16])
                    enc = self._tok(list(premises), list(hypotheses), truncation=True,
                                    max_length=MAX_TOKENS, padding=True, return_tensors="pt")
                    with torch.inference_mode():
                        probs = self._model(**enc).logits.softmax(-1)
                    out.extend((float(p[self._e]), float(p[self._c])) for p in probs)
            except Exception:
                self._score_error = True
                raise
            self._score_error = False
        return out


def judge(scorer, sentences: list[str], candidates: list[tuple[str, list[str]]]) -> list[Stance]:
    """Classify each candidate `(claim, snippets_that_retrieved_it)` against the user's sentences.

    Fails closed: if the model cannot be loaded or scoring raises, every candidate is "unverified".
    """
    if not candidates:
        return []
    try:
        if scorer.available:
            return _judge(scorer, sentences, candidates)
    except Exception:
        log.exception("NLI scoring failed")
    return [Stance("unverified") for _ in candidates]


def _judge(scorer, sentences: list[str], candidates: list[tuple[str, list[str]]]) -> list[Stance]:
    premises = [list(dict.fromkeys([*snippets, *sentences])) for _, snippets in candidates]
    pairs = [(p, claim) for (claim, _), group in zip(candidates, premises) for p in group]
    scores = iter(scorer.score(pairs))
    results, needs_reverse = [], []
    for i, group in enumerate(premises):
        by_text = {p: next(scores) for p in group}
        entail = max(e for e, _ in by_text.values())
        contra = max(by_text[s][1] for s in sentences)
        results.append([entail, contra])
        if entail >= T_ENTAIL and contra < T_CONTRA:
            needs_reverse.append(i)

    # second look in the other direction, only where we are about to assert a match
    if needs_reverse:
        reverse = iter(scorer.score(
            [(candidates[i][0], s) for i in needs_reverse for s in sentences]))
        for i in needs_reverse:
            results[i][1] = max(results[i][1], *(next(reverse)[1] for _ in sentences))

    out = []
    for entail, contra in results:
        if entail >= T_ENTAIL:
            label = "same" if contra < T_CONTRA else "unclear"
        else:
            label = "opposite" if contra >= T_CONTRA else "related"
        out.append(Stance(label, round(entail, 3), round(contra, 3)))
    return out
