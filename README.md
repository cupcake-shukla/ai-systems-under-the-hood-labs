# AI Systems Under the Hood: Labs

Runnable code for the lessons on **[AI Systems Under the Hood](https://ai-systems-under-the-hood.vercel.app)**, my free, visual site for learning how AI actually works.

The site explains each idea with pictures and playgrounds. This repo is the other half: the same idea built from scratch, in one short Python file, with nothing hidden inside a library. If you can read a `for` loop, you can follow it.

The labs use the same running example as the lessons, a chai stall near a metro station. Where a lesson shows specific numbers, the tests check that the code prints the same ones. Where the lesson's playground uses data that isn't published, the lab uses its own small example and says so.

## Labs

| Lab | Lesson on the site | What you build | Status |
|---|---|---|---|
| [tokens](labs/tokens) | Tokens: how AI reads text | A byte-pair encoding tokenizer from scratch | Ready |
| [next-word](labs/next-word) | Predicting the next word | A one-word-back language model, softmax and temperature | Ready |
| [embeddings](labs/embeddings) | Embeddings: meaning as coordinates | Word coordinates learned from co-occurrence and SVD, cosine similarity | Ready |
| [fit-a-line](labs/fit-a-line) | Learning from examples, Loss, Gradient descent | A two-dial line, MAE vs MSE, gradient descent with good and bad learning rates | Ready |
| [prompt-travels](labs/prompt-travels) | How a prompt travels | The request, tokens, prefill vs decode, KV cache, streaming, stop reasons, cost | Ready |
| [structured-outputs](labs/structured-outputs) | Structured outputs | A JSON Schema validator, the retry loop, and strict mode's token masking | Ready |
| [classification](labs/classification) | Yes or no: probability and the threshold | Logistic regression trained with gradient descent, thresholds, confusion matrix, log loss, softmax | Ready |

## Run it

You need Python 3.10 or newer.

```bash
git clone https://github.com/cupcake-shukla/ai-systems-under-the-hood-labs.git
cd ai-systems-under-the-hood-labs
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python labs/classification/classification.py
python labs/fit-a-line/fit_line.py
python labs/tokens/tokenizer.py
```

Every lab runs the same way: `python labs/<lab>/<file>.py`.

Each lab prints its steps in the terminal and saves a chart to `out/`.

Run the checks:

```bash
pytest
```

## How to use this with the site

1. Read the lesson on the site first and play with the playground.
2. Run the lab and match what it prints to what the lesson said.
3. Then break things. Change a number, a threshold, the learning rate or the temperature, and predict what will happen before you run it again. That's where the learning happens.

## Rules for the code

- One lesson, one folder, one main file. No frameworks.
- numpy only for the maths. matplotlib is optional, for charts.
- Plain words in comments. If a comment needs a textbook to understand, rewrite it.
- Tests pin the numbers the lesson shows, so the site and the code can't drift apart.

## Contributing

Found a bug, a confusing comment or a better explanation? Issues and pull requests are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md).

## Credits

The lesson order follows Google's [Machine Learning Crash Course](https://developers.google.com/machine-learning/crash-course), which I recommend alongside the site. The explanations, examples and code here are my own.

Built by [Shubham Shukla](https://www.linkedin.com/in/shubham-shukla20/). MIT licensed.
