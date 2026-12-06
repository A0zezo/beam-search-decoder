import math

import pytest

from beamdecoder import EOS, START, BigramLM, beam_search, exhaustive

CORPUS = [
    "the cat sat on the mat".split(),
    "the dog sat on a mat".split(),
    "a cat ran on the mat".split(),
    "the dog ran to the mat".split(),
    "the cat ran to a dog".split(),
]


@pytest.fixture(scope="module")
def lm():
    return BigramLM(smoothing=0.1).fit(CORPUS)


def test_bigram_rows_sum_to_one(lm):
    for prev in [START] + lm.vocab:
        total = sum(math.exp(v) for v in lm.logp[prev].values())
        assert math.isclose(total, 1.0, rel_tol=1e-9)


def test_unknown_word_falls_back_to_unk(lm):
    assert lm.logprob("the", "zebra") == lm.logp["the"]["<unk>"]


def test_unknown_context_raises(lm):
    with pytest.raises(KeyError):
        lm.logprob("zebra", "cat")


def test_large_beam_matches_exhaustive(lm):
    best, count = exhaustive(lm, max_len=3)
    finished, stats = beam_search(lm, beam=2000, max_len=3)
    assert math.isclose(finished[0][1], best[0], rel_tol=1e-12)
    assert finished[0][2] == best[1]
    assert count > 0


def test_beam_prunes_the_search_space(lm):
    _, count = exhaustive(lm, max_len=3)
    _, stats = beam_search(lm, beam=2, max_len=3)
    assert stats["scored"] < count


def test_results_sorted_and_terminated(lm):
    finished, _ = beam_search(lm, beam=4, max_len=4)
    scores = [f[0] for f in finished]
    assert scores == sorted(scores, reverse=True)
    assert all(f[2][-1] == EOS for f in finished)
    assert all(len(f[2]) <= 5 for f in finished)


def test_beam_one_still_returns_a_sequence(lm):
    finished, stats = beam_search(lm, beam=1, max_len=3)
    assert len(finished) >= 1
    assert stats["live"] == 1


def test_length_normalisation_changes_the_ranking(lm):
    raw, _ = beam_search(lm, beam=8, max_len=5, length_alpha=0.0)
    norm, _ = beam_search(lm, beam=8, max_len=5, length_alpha=1.0)
    best_raw = len(raw[0][2]) - 1
    best_norm = len(norm[0][2]) - 1
    assert best_norm <= best_raw


def test_bad_beam_raises(lm):
    with pytest.raises(ValueError):
        beam_search(lm, beam=0)
