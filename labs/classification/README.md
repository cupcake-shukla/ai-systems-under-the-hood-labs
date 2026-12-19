# Lab: Yes or no: probability and the threshold

Lesson: **Yes or no: probability and the threshold** on [AI Systems Under the Hood](https://ai-systems-under-the-hood.vercel.app)
Go further: Google MLCC, [Logistic regression](https://developers.google.com/machine-learning/crash-course/logistic-regression) and [Thresholds and the confusion matrix](https://developers.google.com/machine-learning/crash-course/classification/thresholding)

## The story

A chai stall owner pays a helper on busy days (150 cups or more). He has 18 past days of temperature and whether the day was busy. He doesn't need "173 cups". He needs to know whether to call the helper in tomorrow.

## What you build

| Step | In the code |
|---|---|
| Why a straight line breaks (it says 129% chance) | `straight_line_fit` |
| The squeeze: any number in, 0 to 1 out | `sigmoid` |
| Training with gradient descent on log loss | `train_logistic` |
| Probability first, decision second | `predict_proba`, `confusion` |
| Picking the threshold by what mistakes cost | `cutoff_temperature`, `money_lost` |
| Why LLMs are classifiers with ~100,000 answers | `softmax` |

## Run

```bash
python labs/classification/classification.py
```

You should see the model learn `z = 8.2 − 0.36 × temp`, and then the key result of the lesson:

```
  thr  cut-off   TP FP FN TN  accuracy  money lost
  0.2   26.6 C   9  4  0  5   78%      Rs 2,400
  0.5   22.8 C   7  2  2  7   78%      Rs 4,200
  0.8   18.9 C   5  0  4  9   78%      Rs 6,000
```

Same model and the same accuracy, but three very different businesses. The model gives the odds; the owner picks the threshold.

## Try this

1. Train with `lr=5`, then `lr=50`. One still finds 8.2 and −0.36; the other gets stuck at a worse loss. Why? (Gradient descent lesson: steps too big jump over the valley.)
2. Remove the rescaling of temperature and train on raw values. How many more steps does it need?
3. Make a missed busy day cost Rs 3,000. Which threshold wins now?
4. Flip one label in `BUSY` (a "nephew wrote it down wrong" day). How much do the dials move?
