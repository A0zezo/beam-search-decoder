import math

from beamdecoder import BigramLM, beam_search, exhaustive

CORPUS = [
    "the cat sat on the mat".split(),
    "the dog sat on a mat".split(),
    "a cat ran on the mat".split(),
    "the dog ran to the mat".split(),
    "the cat ran to a dog".split(),
    "a dog sat on the mat".split(),
    "the cat ran on a mat".split(),
]

lm = BigramLM(smoothing=0.1).fit(CORPUS)
print(f"corpus: {len(CORPUS)} sentences, vocabulary {len(lm.vocab)} words")
print(f"  {lm.vocab}")

best, count = exhaustive(lm, max_len=3)
print(f"\nexhaustive search over every sequence of <=3 words ending in </s>:")
print(f"  {count} sequences scored")
print(f"  best raw logprob {best[0]:.4f} (prob {math.exp(best[0]):.6f})")
print(f"  {' '.join(best[1])}")

print("\nbeam search, max_len=3, no length normalisation")
print(f"  {'beam':>4} {'scored':>7} {'norm score':>11} {'sequence':<28} equals exact best")
for beam in (1, 2, 4, 8, 64):
    fin, st = beam_search(lm, beam=beam, max_len=3)
    top = fin[0]
    print(f"  {beam:>4} {st['scored']:>7} {top[0]:>11.4f} {' '.join(top[2]):<28} {top[2] == best[1]}")

print("\ntop-3 at beam=8")
fin, _ = beam_search(lm, beam=8, max_len=3)
for norm, raw, seq in fin[:3]:
    print(f"  {norm:>9.4f}  prob {math.exp(raw):.6f}  {' '.join(seq)}")

print("\nlength normalisation (beam=8, max_len=5)")
for alpha in (0.0, 0.5, 1.0):
    fin, st = beam_search(lm, beam=8, max_len=5, length_alpha=alpha)
    top = fin[0]
    print(f"  alpha={alpha:<4} top norm {top[0]:>8.4f} raw {top[1]:>8.4f} "
          f"-> {' '.join(top[2])} ({len(top[2]) - 1} words, scored {st['scored']})")
