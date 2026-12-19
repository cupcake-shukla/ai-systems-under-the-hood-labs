# Lab: Fit a line (learning from examples, loss, gradient descent)

Lessons on [AI Systems Under the Hood](https://ai-systems-under-the-hood.vercel.app): **Learning from examples**, **Loss: how wrong is the model?** and **Gradient descent: finding the best line**
Go further: Google MLCC, [Linear regression](https://developers.google.com/machine-learning/crash-course/linear-regression), [Loss](https://developers.google.com/machine-learning/crash-course/linear-regression/loss) and [Gradient descent](https://developers.google.com/machine-learning/crash-course/linear-regression/gradient-descent)

> The [ten training days](../../data/chai_days.csv) match the playground. The weight reaches −4.943 after five steps and −4.957 after six. At one decimal place, the sixth step displays −5.0.

## What you build

A two-dial model (cups = bias + weight × temperature), two ways to score it (MAE and MSE), and gradient descent that walks downhill to the best line, checked against the exact answer.

## Run

```bash
python labs/fit-a-line/fit_line.py
```

```
  Line A: cups = 250 -5 x temp   MAE   4.5   MSE   27.5
  Line B: cups = 200 -3 x temp   MAE  18.5   MSE  483.1

  lr 0.00050 (just right):  -1.00   -3.58   -4.48   -4.79   -4.90   -4.94   -4.96
  lr 0.00005 (too small ):  -1.00   -1.26   -1.50   -1.72   -1.93   -2.13   -2.32
  lr 0.00169 (too big   ):  -1.00   -9.71    0.71  -11.76    3.16  -14.69    6.68
```

It also adds the Diwali day (400 cups at 30 °C) to show how one odd day drags the whole line, and how much harder MSE punishes it than MAE.

## Try this

1. Start gradient descent from w = −10 instead of −1. Does it still find −5?
2. Fit the line with MAE instead of MSE (hint: the slope is the sign of the miss). Does the Diwali day drag it as much?
3. Which is a feature and which is a hyperparameter: temperature, or the learning rate?
