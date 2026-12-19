# Lab: Predicting the next word

Lesson: **Predicting the next word** on [AI Systems Under the Hood](https://ai-systems-under-the-hood.vercel.app)

## What you build

The smallest possible language model: it looks only at the previous word, and it learns by counting a few sentences about a chai stall. Then: scores to probabilities with softmax, what temperature does to them, and writing one word at a time.

## Run

```bash
python labs/next-word/next_word.py
```

Things to look for:

- After "the": stall 0.67, metro 0.33. Temperature 0.5 sharpens that to 0.80 / 0.20, and temperature 2 flattens it to 0.59 / 0.41.
- With temperature 1 the sentences wander, because the model only looks one word back. Real models look back over the whole text with attention (see the transformers lab).
- "customers love cold coffee in winter." Every word pair was in the training text, but the sentence is false: the training text says summer. Likely isn't the same as true.

## Try this

1. Add more sentences and see which next words become more likely.
2. Make the model look two words back instead of one. Do the sentences wander less?
3. Find a seed that writes something true but never seen in training.
