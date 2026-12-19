# Lab: Embeddings: meaning as coordinates

Lesson: **Embeddings: meaning as coordinates** on [AI Systems Under the Hood](https://ai-systems-under-the-hood.vercel.app)
Go further: Google MLCC, [Embeddings](https://developers.google.com/machine-learning/crash-course/embeddings)

## What you build

Word coordinates learned from nothing but 15 sentences about a chai stall: count which words appear near each other, keep the "more often than chance" part (PPMI), and squash it to 5 numbers per word with SVD. Then measure closeness with cosine similarity.

## Run

```bash
python labs/embeddings/embeddings.py
```

```
  chai     -> tea 0.99, coffee 0.96, orders 0.95
  stall    -> shop 1.00, cafe 1.00, opens 0.88

  chai   ~ metro   -0.07
```

Nobody told it that chai and coffee are drinks. They end up close because they keep the same company. Real embedding models learn from billions of sentences, but the idea is the same.

## Try this

1. Add sentences where "chai" appears with "metro". What happens to their similarity?
2. Change `dims` from 5 to 2 and plot the words. Which groups form?
3. Remove the PPMI step and use raw counts. Do common words start to crowd everything?
