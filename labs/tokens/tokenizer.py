"""
Tokens: how AI reads text
=========================

Companion lab for the lesson "Tokens: how AI reads text"
on AI Systems Under the Hood (https://ai-systems-under-the-hood.vercel.app).

A model never sees letters or words. It sees token ids. This lab builds a
byte-pair encoding (BPE) tokenizer from scratch, the same family of method
real LLM tokenizers use, trained on a few lines about a chai stall.

The idea in one line: start with single characters, then keep gluing
together the pair that appears most often, until you have the vocabulary
size you want.

Run it:
    python labs/tokens/tokenizer.py

Note: real tokenizers work on bytes, learn ~100,000 merges from huge
amounts of text, and handle spaces a little differently. The idea is the
same; this lab keeps it small enough to read.
"""

from collections import Counter

CORPUS = """
chai chai chai masala chai ginger chai cutting chai
the chai stall near the metro sells masala chai and ginger chai
customers order chai in the morning and chai in the evening
the stall sells bun maska with chai
""".split()

END = "_"   # marks the end of a word, so "chai" and "chair" stay different


def word_to_symbols(word):
    return tuple(word) + (END,)


def count_pairs(word_counts):
    pairs = Counter()
    for symbols, n in word_counts.items():
        for a, b in zip(symbols, symbols[1:]):
            pairs[(a, b)] += n
    return pairs


def merge_pair(symbols, pair):
    out, i = [], 0
    while i < len(symbols):
        if i < len(symbols) - 1 and (symbols[i], symbols[i + 1]) == pair:
            out.append(symbols[i] + symbols[i + 1])
            i += 2
        else:
            out.append(symbols[i])
            i += 1
    return tuple(out)


def train_bpe(words, num_merges):
    """Learn the merge rules. Returns them in the order they were learned."""
    word_counts = Counter(word_to_symbols(w) for w in words)
    merges = []
    for _ in range(num_merges):
        pairs = count_pairs(word_counts)
        if not pairs:
            break
        # Most frequent pair; ties broken alphabetically so runs repeat.
        best = max(sorted(pairs), key=lambda p: pairs[p])
        if pairs[best] < 2:
            break
        merges.append(best)
        word_counts = Counter({merge_pair(s, best): n
                               for s, n in word_counts.items()})
    return merges


def tokenize(text, merges):
    """Split new text using the learned merges, in the same order."""
    tokens = []
    for word in text.lower().split():
        symbols = word_to_symbols(word)
        for pair in merges:
            symbols = merge_pair(symbols, pair)
        tokens.extend(symbols)
    return tokens


def build_vocab(merges):
    """Every token the tokenizer can produce gets an id number."""
    letters = sorted(set("".join(CORPUS)) | {END})
    vocab = letters + ["".join(p) for p in merges]
    return {tok: i for i, tok in enumerate(vocab)}


def to_ids(tokens, vocab):
    return [vocab.get(t, -1) for t in tokens]


def main():
    merges = train_bpe(CORPUS, num_merges=30)
    vocab = build_vocab(merges)

    print("The first merges it learned (most frequent pairs first):")
    for i, (a, b) in enumerate(merges[:10], 1):
        print(f"  {i:>2}. '{a}' + '{b}' -> '{a + b}'")
    print(f"  ... {len(merges)} merges, vocabulary of {len(vocab)} tokens\n")

    examples = [
        "masala chai",           # seen often: a few big pieces
        "chai stall",
        "chaiwala",              # new word: built from known pieces
        "cappuccino",            # never seen: falls apart into letters
    ]
    print("Tokenizing (a lone _ is the end-of-word marker):")
    for text in examples:
        toks = tokenize(text, merges)
        shown = " | ".join(t.replace(END, "") or "_" for t in toks)
        print(f"  {text!r:16} -> {len(toks):2d} tokens: {shown}")
    print()

    toks = tokenize("masala chai", merges)
    print("What the model actually receives is numbers:")
    print(f"  'masala chai' -> {to_ids(toks, vocab)}\n")

    print("Why this matters:")
    print("  - Common words cost 1 token; rare words cost many.")
    print("  - You pay per token, and the context window is counted in tokens.")
    print("  - Words the tokenizer rarely saw (other languages, names, code)")
    print("    split into more pieces, so they cost more and fill the window")
    print("    faster.")


if __name__ == "__main__":
    main()
