# beam-search-decoder

Beam search over a bigram language model, with exhaustive search to check it against on a space small enough to enumerate.

## What is here

- `beamdecoder/lm.py` - `BigramLM` with add-k smoothing in log space, an UNK fallback for unseen words, `sequence_logprob`.
- `beamdecoder/decode.py` - `beam_search` (log-space scores, optional length normalisation, counts of scored expansions) and `exhaustive` for the reference answer.
- `tests/test_decode.py` - a large beam reproduces the exhaustive best exactly, a small beam scores strictly fewer hypotheses, results are sorted and end in `</s>`, length normalisation changes the ranking, `beam=1` still returns a sequence.
- `demo.py` - a 7-sentence corpus, exhaustive reference, beam widths 1 to 64, and a length-normalisation sweep.

## Run it

```
python3 -m pytest -q     # standard library only
python3 demo.py
```

## Real output (`python3 demo.py`, this machine)

```
corpus: 7 sentences, vocabulary 9 words
  ['a', 'cat', 'dog', 'mat', 'on', 'ran', 'sat', 'the', 'to']

exhaustive search over every sequence of <=3 words ending in </s>:
  91 sequences scored
  best raw logprob -1.5160 (prob 0.219593)
  the mat </s>

beam search, max_len=3, no length normalisation
  beam  scored  norm score sequence                     equals exact best
     1      30     -1.5160 the mat </s>                 True
     2      50     -1.5160 the mat </s>                 True
     4      90     -1.5160 the mat </s>                 True
     8     170     -1.5160 the mat </s>                 True
    64     740     -1.5160 the mat </s>                 True

top-3 at beam=8
    -1.5160  prob 0.219593  the mat </s>
    -2.5681  prob 0.076682  a mat </s>
    -3.5672  prob 0.028236  the dog </s>

length normalisation (beam=8, max_len=5)
  alpha=0.0  top norm  -1.5160 raw  -1.5160 -> the mat </s> (2 words, scored 330)
  alpha=0.5  top norm  -1.0720 raw  -1.5160 -> the mat </s> (2 words, scored 330)
  alpha=1.0  top norm  -0.7580 raw  -1.5160 -> the mat </s> (2 words, scored 330)
```

Tests: `9 passed in 0.01s`

## What the numbers say

- Exhaustive search over all 91 sequences of up to three words gives `the mat </s>` at logprob -1.5160 (p = 0.2196). Every beam width from 1 to 64 returns the same sequence.
- Beam search is not free: `beam=1` scores 30 expansions, `beam=64` scores 740, more than the 91 sequences exhaustive search needs, because every live hypothesis is expanded over the whole vocabulary at every step.
- This toy model is too easy to show the failure mode beam search is known for. With nine words and strong bigram counts the best prefix is never pruned, so a narrow beam is enough. On a real vocabulary the pruning error shows up.
- Length normalisation rescales the scores (alpha 0 to 1 moves the top score from -1.516 to -0.758) without changing the winner here, because the best sequence is also the shortest one.

## Limits

- Bigram only, so there is no long-range context; a trigram or neural LM is what makes beam search interesting.
- No sampling, no top-k/top-p, no repetition penalty, no UNK-aware scoring beyond the smoothing fallback.
- The exhaustive reference is only tractable for tiny vocabularies, which is why the comparison is limited to three-word sequences.
