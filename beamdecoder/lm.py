"""Bigram language model with add-k smoothing, in log space."""
from __future__ import annotations

import math
from collections import Counter

START = "<s>"
EOS = "</s>"
UNK = "<unk>"


class BigramLM:
    def __init__(self, smoothing: float = 0.1):
        if smoothing <= 0:
            raise ValueError("smoothing must be positive")
        self.smoothing = smoothing
        self.vocab: list[str] = []
        self.logp: dict[str, dict[str, float]] = {}
        self.counts: dict[str, Counter] = {}

    def fit(self, sentences):
        vocab = sorted({w for s in sentences for w in s})
        self.vocab = vocab
        counts = {prev: Counter() for prev in [START] + vocab}
        for sent in sentences:
            prev = START
            for word in list(sent) + [EOS]:
                counts[prev][word] += 1
                prev = word if word != EOS else START
        self.counts = counts
        candidates = vocab + [EOS, UNK]
        k = self.smoothing
        self.logp = {}
        for prev, row in counts.items():
            denom = sum(row.values()) + k * len(candidates)
            self.logp[prev] = {w: math.log((row[w] + k) / denom) for w in candidates}
        return self

    def logprob(self, prev: str, word: str) -> float:
        row = self.logp.get(prev)
        if row is None:
            raise KeyError(f"unknown context {prev!r}")
        return row.get(word, row[UNK])

    def sequence_logprob(self, seq) -> float:
        prev, total = START, 0.0
        for word in seq:
            total += self.logprob(prev, word)
            prev = word
        return total

    def probability(self, seq) -> float:
        return math.exp(self.sequence_logprob(seq))
