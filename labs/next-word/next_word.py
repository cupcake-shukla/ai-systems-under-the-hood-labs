"""
Predicting the next word
========================

Companion lab for the lesson "Predicting the next word"
on AI Systems Under the Hood (https://ai-systems-under-the-hood.vercel.app).

An LLM writes one token at a time: score every possible next token, turn
the scores into probabilities, pick one, repeat. This lab builds the
smallest possible version: a model that only looks at the previous word,
learned by counting a few sentences about a chai stall.

Then it shows what temperature does to those probabilities, and why
"likely" and "true" are not the same thing.

Run it:
    python labs/next-word/next_word.py
"""

from collections import Counter, defaultdict

import numpy as np

TEXT = """
ravi sells masala chai at the stall .
ravi sells ginger chai at the stall .
ravi sells masala chai near the metro .
customers love masala chai in winter .
customers love cold coffee in summer .
the stall opens at six .
the stall is near the metro .
"""


def train_counts(text):
    """For every word, count which words came straight after it."""
    words = text.split()
    follows = defaultdict(Counter)
    for a, b in zip(words, words[1:]):
        if a != ".":
            follows[a][b] += 1
    return follows


def scores_for(word, follows):
    """
    A real model outputs a score (a 'logit') for every token. Ours uses
    the log of how often each word followed: seen more often, higher score.
    """
    options = follows[word]
    names = sorted(options)
    return names, np.log(np.array([options[n] for n in names], dtype=float))


def softmax(scores, temperature=1.0):
    """Scores -> probabilities. Temperature divides the scores first."""
    if temperature == 0:                      # greedy: always the top one
        p = np.zeros_like(scores)
        p[np.argmax(scores)] = 1.0
        return p
    z = scores / temperature
    e = np.exp(z - z.max())
    return e / e.sum()


def generate(start, follows, temperature=1.0, max_words=12, seed=0):
    rng = np.random.default_rng(seed)
    out = [start]
    while len(out) < max_words and out[-1] in follows:
        names, scores = scores_for(out[-1], follows)
        p = softmax(scores, temperature)
        out.append(names[rng.choice(len(names), p=p)] if temperature
                   else names[int(np.argmax(p))])
        if out[-1] == ".":
            break
    return " ".join(out)


def main():
    follows = train_counts(TEXT)

    print("What came after 'sells' in the training text:")
    print(f"  {dict(follows['sells'])}")
    names, scores = scores_for("sells", follows)
    print("  as probabilities:",
          {n: round(float(p), 2) for n, p in zip(names, softmax(scores))})
    print()

    names, scores = scores_for("the", follows)
    print("After 'the' (stall 4 times, metro 2 times):")
    for t in (0, 0.5, 1.0, 2.0):
        p = softmax(scores, t)
        print(f"  temperature {t:<3}: " +
              ", ".join(f"{n} {v:.2f}" for n, v in zip(names, p)))
    print("  Low temperature: the favourite wins more. High: flatter, more"
          " surprises.\n")

    print("Writing one word at a time, from 'ravi':")
    print(f"  temperature 0   : {generate('ravi', follows, 0)}")
    for seed in range(3):
        print(f"  temperature 1.0 : {generate('ravi', follows, 1.0, seed=seed)}")
    print("  Looking only one word back, it loses the thread. Real models")
    print("  look back over the whole text with attention (transformers lab).")
    print()

    print("Likely is not the same as true:")
    print(f"  from 'customers': {generate('customers', follows, 1.0, seed=0)}")
    print("  The training text says cold coffee sells in SUMMER. Every word")
    print("  pair here was seen in training, so each step looked likely, but")
    print("  the sentence is false. The model knows what tends to come next,")
    print("  not what is true. (More on this in 'Why AI makes things up'.)")


if __name__ == "__main__":
    main()
