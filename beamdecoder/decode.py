"""Beam search over a bigram LM, plus exhaustive search for small spaces."""
from __future__ import annotations

import itertools

from .lm import EOS, START, BigramLM


def _normalise(score: float, n_tokens: int, alpha: float) -> float:
    return score / (max(n_tokens, 1) ** alpha)


def beam_search(lm: BigramLM, beam: int = 4, max_len: int = 5, length_alpha: float = 0.0):
    """Returns (finished, stats).

    finished: list of (normalised_score, raw_score, sequence) sorted best first.
    stats: number of (hypothesis, next word) pairs scored, and live hypotheses kept.
    """
    if beam < 1:
        raise ValueError("beam must be >= 1")
    candidates = list(lm.vocab) + [EOS]
    live = [(0.0, [START])]
    finished = []
    scored = 0
    for _ in range(max_len):
        expansions = []
        for score, seq in live:
            prev = seq[-1]
            for word in candidates:
                new_score = score + lm.logprob(prev, word)
                scored += 1
                if word == EOS:
                    seq_out = seq[1:] + [EOS]
                    n_tokens = len(seq_out) - 1
                    finished.append((_normalise(new_score, n_tokens, length_alpha), new_score, seq_out))
                else:
                    expansions.append((new_score, seq + [word]))
        if not expansions:
            break
        expansions.sort(key=lambda x: _normalise(x[0], len(x[1]) - 1, length_alpha), reverse=True)
        live = expansions[:beam]
    if not finished:
        for score, seq in live:
            seq_out = seq[1:] + [EOS]
            n_tokens = len(seq_out) - 1
            new_score = score + lm.logprob(seq[-1], EOS)
            finished.append((_normalise(new_score, n_tokens, length_alpha), new_score, seq_out))
    finished.sort(key=lambda x: x[0], reverse=True)
    return finished, {"scored": scored, "live": len(live)}


def exhaustive(lm: BigramLM, max_len: int = 4):
    """Every sequence of up to max_len words followed by EOS. Returns (best, count)."""
    best = None
    count = 0
    for length in range(1, max_len + 1):
        for combo in itertools.product(lm.vocab, repeat=length - 1):
            seq = list(combo) + [EOS]
            score = lm.sequence_logprob(seq)
            count += 1
            if best is None or score > best[0]:
                best = (score, seq)
    return best, count
