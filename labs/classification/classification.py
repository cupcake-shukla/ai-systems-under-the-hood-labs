"""
Yes or no: probability and the threshold
=========================================

Companion lab for the lesson "Yes or no: probability and the threshold"
on AI Systems Under the Hood (https://ai-systems-under-the-hood.vercel.app).

The story: a chai stall owner pays a helper on busy days (150+ cups).
He has 18 past days of "temperature -> was it busy?". We build, from
scratch with only numpy, the model that turns temperature into a
probability, then let a person pick the threshold.

Run it:
    python labs/classification/classification.py

Every number printed here matches the lesson on the site.
"""

import numpy as np

# ---------------------------------------------------------------------------
# Step 1: the data. 18 past days, illustrative numbers from the lesson.
# Feature = temperature (what we know). Label = busy or not (what we want).
# ---------------------------------------------------------------------------
TEMPS = np.array([10, 12, 14, 16, 18, 19, 20, 21, 22,
                  23, 24, 25, 26, 28, 30, 33, 36, 40], dtype=float)
BUSY = np.array([1, 1, 1, 1, 1, 0, 1, 1, 0,
                 1, 0, 0, 1, 0, 0, 0, 0, 0], dtype=float)

# Illustrative money from the lesson: a helper costs Rs 600 a day,
# a busy day without help loses about Rs 1,500.
HELPER_COST = 600
MISSED_BUSY_COST = 1500


# ---------------------------------------------------------------------------
# Step 2: why a straight line breaks.
# Fit an ordinary line through the 0s and 1s and look at the ends.
# ---------------------------------------------------------------------------
def straight_line_fit(x, y):
    """Least-squares line y = b + w*x. Returns (b, w)."""
    w, b = np.polyfit(x, y, deg=1)
    return b, w


# ---------------------------------------------------------------------------
# Step 3: the squeeze. Any number in, a value between 0 and 1 out.
# ---------------------------------------------------------------------------
def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def predict_proba(temps, b, w):
    """Line first (z = b + w*temp), then squeeze it into a probability."""
    return sigmoid(b + w * temps)


# ---------------------------------------------------------------------------
# Step 8 (used for training): log loss.
# Average of -ln(probability the model gave to what actually happened).
# Confident and wrong is punished hardest.
# ---------------------------------------------------------------------------
def log_loss(y, p, eps=1e-12):
    p = np.clip(p, eps, 1 - eps)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


# ---------------------------------------------------------------------------
# Training: plain gradient descent, the same loop as the gradient-descent
# lesson: loss -> slope -> small step -> repeat.
#
# One practical trick: we first rescale temperature to "how many standard
# deviations from the average". Raw temperatures (10 to 40) make the valley
# long and thin, so one learning rate can't suit both dials. Rescaling makes
# it round. (This is exactly the "Data is the textbook" lesson.)
# After training we convert the dials back to plain-temperature units.
# ---------------------------------------------------------------------------
def train_logistic(x, y, lr=0.5, steps=5000):
    mean, std = x.mean(), x.std()
    xs = (x - mean) / std
    b_s, w_s = 0.0, 0.0
    history = []
    for step in range(steps):
        p = sigmoid(b_s + w_s * xs)
        # The slope of log loss has a famously tidy form: (p - y).
        grad_b = np.mean(p - y)
        grad_w = np.mean((p - y) * xs)
        b_s -= lr * grad_b
        w_s -= lr * grad_w
        if step % 1000 == 0:
            history.append((step, log_loss(y, p)))
    # Undo the rescaling: z = b_s + w_s * (x - mean) / std
    w = w_s / std
    b = b_s - w_s * mean / std
    return b, w, history


# ---------------------------------------------------------------------------
# Steps 5-7: probability first, decision second.
# The threshold is chosen by a person, after training.
# ---------------------------------------------------------------------------
def confusion(y, p, threshold):
    pred = (p >= threshold).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    return tp, fp, fn, tn


def cutoff_temperature(b, w, threshold):
    """Temperature where P(busy) equals the threshold."""
    logit = np.log(threshold / (1 - threshold))
    return (logit - b) / w


def money_lost(fp, fn):
    return fp * HELPER_COST + fn * MISSED_BUSY_COST


# ---------------------------------------------------------------------------
# Step 9: an LLM is a classifier with ~100,000 answers.
# Softmax is the many-class version of the sigmoid.
# ---------------------------------------------------------------------------
def softmax(scores, temperature=1.0):
    z = np.asarray(scores, dtype=float) / temperature
    z = z - z.max()  # numerical safety; doesn't change the answer
    e = np.exp(z)
    return e / e.sum()


def main():
    print("Step 1: 18 past days,", int(BUSY.sum()), "busy and",
          int(len(BUSY) - BUSY.sum()), "quiet.\n")

    lb, lw = straight_line_fit(TEMPS, BUSY)
    print("Step 2: a straight line through the 0s and 1s says")
    for t in (5, 45):
        print(f"  at {t} C: {lb + lw * t:+.2f}  <- not a valid chance")
    print()

    print("Step 3: the squeeze")
    for z in (-4, -2, 0, 2, 4):
        print(f"  sigmoid({z:+d}) = {sigmoid(z):.2f}")
    print()

    b, w, history = train_logistic(TEMPS, BUSY)
    print("Training (gradient descent on log loss):")
    for step, loss in history:
        print(f"  step {step:>5}: log loss {loss:.3f}")
    print(f"  learned: z = {b:.3f} {w:+.4f} x temp")
    # The lesson rounds the dials to 8.2 and -0.36. We use the rounded
    # dials from here on so every number matches the site exactly.
    b, w = round(b, 1), round(w, 2)
    print(f"  rounded, as in the lesson: z = {b} {w:+} x temp\n")

    p = predict_proba(TEMPS, b, w)
    print("Probability of a busy day:")
    for t in (10, 15, 18, 20, 22, 24, 26, 30, 35):
        print(f"  {t:>2} C: {predict_proba(t, b, w):.2f}")
    print(f"  50% point: about {cutoff_temperature(b, w, 0.5):.1f} C\n")

    print("Same model, three thresholds (the owner's choice):")
    print("  thr  cut-off   TP FP FN TN  accuracy  money lost")
    for thr in (0.2, 0.5, 0.8):
        tp, fp, fn, tn = confusion(BUSY, p, thr)
        acc = (tp + tn) / len(BUSY)
        print(f"  {thr:.1f}  {cutoff_temperature(b, w, thr):5.1f} C  "
              f"{tp:2d} {fp:2d} {fn:2d} {tn:2d}   {acc:.0%}      "
              f"Rs {money_lost(fp, fn):,}")
    print("  Same accuracy, three very different businesses.\n")

    print("Log loss: how surprised was the model?")
    for given in (0.9, 0.6, 0.4, 0.01):
        print(f"  gave {given:.2f} to the truth -> penalty {-np.log(given):.2f}")
    print(f"  average on our 18 days: {log_loss(BUSY, p):.2f}\n")

    print("Step 9: softmax, the many-answer squeeze an LLM uses")
    scores = {"chai": 3.0, "coffee": 2.0, "water": 0.5}
    probs = softmax(list(scores.values()))
    for word, pr in zip(scores, probs):
        print(f"  next word '{word}': {pr:.2f}")

    _maybe_plot(b, w)


def _maybe_plot(b, w):
    """Saves out/classification.png if matplotlib is installed."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    from pathlib import Path
    out = Path(__file__).resolve().parents[2] / "out"
    out.mkdir(exist_ok=True)
    xs = np.linspace(5, 42, 300)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.scatter(TEMPS, BUSY, color="#1f3a68", zorder=3, label="past days")
    ax.plot(xs, predict_proba(xs, b, w), color="#e07a1f", lw=2,
            label="P(busy)")
    ax.axhline(0.5, color="grey", ls="--", lw=1, label="threshold 0.5")
    ax.set_xlabel("Temperature (C)")
    ax.set_ylabel("Chance of a busy day")
    ax.set_title("Line first, then squeeze")
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(out / "classification.png", dpi=150)
    print(f"\nSaved a chart to {out / 'classification.png'}")


if __name__ == "__main__":
    main()
