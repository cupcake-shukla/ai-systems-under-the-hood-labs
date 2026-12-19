# Lab: Tokens: how AI reads text

Lesson: **Tokens: how AI reads text** on [AI Systems Under the Hood](https://ai-systems-under-the-hood.vercel.app)
Go further: Andrej Karpathy's [minbpe](https://github.com/karpathy/minbpe), a fuller BPE tokenizer you can read in an evening

## What you build

A byte-pair encoding (BPE) tokenizer from scratch, the same family of method real LLM tokenizers use. Start with single letters and keep gluing together the most frequent pair. It's trained on a few lines about a chai stall, so you can watch every merge.

## Run

```bash
python labs/tokens/tokenizer.py
```

```
  'masala chai'    ->  3 tokens: mas | ala | chai
  'chaiwala'       ->  4 tokens: ch | ai | w | ala
  'cappuccino'     -> 10 tokens: c | a | p | p | u | c | c | in | o | _
```

Common words cost few tokens; words the tokenizer rarely saw fall apart into many. That's why some languages, names and code cost more and fill the context window faster.

## Try this

1. Change `num_merges` to 10, then 60. What happens to "masala chai"?
2. Add a few Hinglish lines to `CORPUS` ("chai bahut acchi hai"). Do those words get cheaper?
3. Why does the tokenizer need the end-of-word marker `_`? Remove it and tokenize "chai chair".
