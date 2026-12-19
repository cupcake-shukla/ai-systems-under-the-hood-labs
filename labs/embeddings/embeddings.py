"""
Embeddings: meaning as coordinates
==================================

Companion lab for the lesson "Embeddings: meaning as coordinates"
on AI Systems Under the Hood (https://ai-systems-under-the-hood.vercel.app).

"You shall know a word by the company it keeps." Words used in similar
places get similar coordinates. This lab learns word coordinates from
nothing but a few sentences about a chai stall:

  1. count which words appear near which (a co-occurrence table),
  2. squash that table down to a few numbers per word (SVD),
  3. measure closeness with cosine similarity.

Nobody tells it that chai and coffee are both drinks. It works that out
from where the words appear.

Run it:
    python labs/embeddings/embeddings.py

Real embedding models learn from billions of sentences with neural
networks and use hundreds or thousands of dimensions. The idea, "similar
company, similar coordinates", is the same.
"""

import numpy as np

SENTENCES = """
i drink hot chai every morning
i drink hot coffee every morning
i drink hot tea every evening
she orders a cup of chai with sugar
she orders a cup of coffee with milk
he orders a cup of tea with sugar
the stall near the metro opens early
the shop near the metro opens early
the cafe near the market opens late
the stall sells snacks and chai
the shop sells snacks and coffee
the cafe sells cake and coffee
rain makes people want hot chai
winter makes people want hot tea
rain and winter bring more customers
""".strip().splitlines()

STOP = {"i", "a", "of", "the", "and", "with", "every", "he", "she", "more",
        "makes", "people", "want"}
WINDOW = 3          # words within 3 places count as "nearby"


def vocabulary(sentences):
    words = sorted({w for s in sentences for w in s.split() if w not in STOP})
    return {w: i for i, w in enumerate(words)}


def cooccurrence(sentences, vocab):
    """How often does each word appear within WINDOW words of each other?"""
    M = np.zeros((len(vocab), len(vocab)))
    for s in sentences:
        toks = s.split()
        for i, a in enumerate(toks):
            if a not in vocab:
                continue
            for j in range(max(0, i - WINDOW), min(len(toks), i + WINDOW + 1)):
                b = toks[j]
                if j != i and b in vocab:
                    M[vocab[a], vocab[b]] += 1
    return M


def ppmi(M):
    """
    Positive pointwise mutual information: 'more often together than
    chance would predict'. Stops common words from dominating.
    """
    total = M.sum()
    row = M.sum(axis=1, keepdims=True)
    col = M.sum(axis=0, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        pmi = np.log((M * total) / (row * col))
    return np.maximum(np.nan_to_num(pmi, neginf=0.0), 0.0)


def embed(sentences, dims=5):
    vocab = vocabulary(sentences)
    P = ppmi(cooccurrence(sentences, vocab))
    U, S, _ = np.linalg.svd(P)
    vectors = U[:, :dims] * S[:dims]       # keep the strongest directions
    return vocab, vectors


def cosine(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na and nb else 0.0


def nearest(word, vocab, vectors, k=3):
    v = vectors[vocab[word]]
    sims = [(other, cosine(v, vectors[i])) for other, i in vocab.items()
            if other != word]
    return sorted(sims, key=lambda p: -p[1])[:k]


def main():
    vocab, vectors = embed(SENTENCES)
    print(f"Learned {vectors.shape[1]} coordinates for each of "
          f"{len(vocab)} words from {len(SENTENCES)} sentences.\n")

    print("Coordinates for a few words (first 3 of 5):")
    for w in ("chai", "coffee", "stall", "shop", "rain"):
        print(f"  {w:7} {np.round(vectors[vocab[w], :3], 2)}")
    print()

    print("Nearest words by meaning (cosine similarity):")
    for w in ("chai", "stall"):
        near = ", ".join(f"{o} {s:.2f}" for o, s in nearest(w, vocab, vectors))
        print(f"  {w:8} -> {near}")
    print()

    pairs = [("chai", "coffee"), ("chai", "tea"), ("stall", "shop"),
             ("chai", "metro"), ("coffee", "opens")]
    print("How close are these pairs? (1 = same direction, 0 = unrelated)")
    for a, b in pairs:
        print(f"  {a:6} ~ {b:7} {cosine(vectors[vocab[a]], vectors[vocab[b]]):5.2f}")
    print("\nNobody labelled chai and coffee as drinks. They ended up close")
    print("because they keep the same company: 'hot', 'cup', 'orders', 'drink'.")


if __name__ == "__main__":
    main()
