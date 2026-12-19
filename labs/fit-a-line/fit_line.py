"""
Fit a line: learning from examples, loss, and gradient descent
==============================================================

Companion lab for three lessons on AI Systems Under the Hood
(https://ai-systems-under-the-hood.vercel.app):
  1. Learning from examples
  2. Loss: how wrong is the model?
  3. Gradient descent: finding the best line

A chai stall owner wants to predict cups sold from the temperature.
The model is a line: cups = bias + weight x temperature. Two dials.
"Learning" means finding the dials that miss the least.

Run it:
    python labs/fit-a-line/fit_line.py

The 10 days match the website playground. See data/README.md.
"""

from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[2] / "data" / "chai_days.csv"


def load_days(path=DATA):
    d = np.loadtxt(path, delimiter=",", skiprows=1)
    return d[:, 0], d[:, 1]


# ---------------------------------------------------------------------------
# Lesson 1: the model is a line with two dials.
# ---------------------------------------------------------------------------
def predict(temp, bias, weight):
    return bias + weight * np.asarray(temp, dtype=float)


# ---------------------------------------------------------------------------
# Lesson 2: loss, one number for "how wrong".
#   MAE: average size of the miss.
#   MSE: average of the miss squared. Big misses count much more.
# ---------------------------------------------------------------------------
def mae(y, pred):
    return float(np.mean(np.abs(y - pred)))


def mse(y, pred):
    return float(np.mean((y - pred) ** 2))


# ---------------------------------------------------------------------------
# Lesson 3: gradient descent. Walking downhill in fog: feel the slope
# under your feet, take a small step downhill, repeat.
# ---------------------------------------------------------------------------
def slope_of_mse_for_weight(temp, cups, bias, weight):
    """How much MSE changes if you nudge the weight up a tiny bit."""
    return float(2 * np.mean(temp * (predict(temp, bias, weight) - cups)))


def descend_weight(temp, cups, start_w, lr, steps, bias=250.0):
    """One dial only (bias held still), as in the lesson."""
    w, path = start_w, [start_w]
    for _ in range(steps):
        w = w - lr * slope_of_mse_for_weight(temp, cups, bias, w)
        path.append(w)
    return path


def descend_both(temp, cups, lr=0.1, steps=200):
    """
    Both dials at once. Temperature is rescaled first so one learning rate
    suits both dials (see the data-features lab), then converted back.
    """
    mean, std = temp.mean(), temp.std()
    x = (temp - mean) / std
    b, w = 0.0, 0.0
    for _ in range(steps):
        miss = b + w * x - cups
        b -= lr * 2 * np.mean(miss)
        w -= lr * 2 * np.mean(miss * x)
    return b - w * mean / std, w / std


def best_line(temp, cups):
    """The exact bottom of the valley, solved directly, to check our walk."""
    w, b = np.polyfit(temp, cups, 1)
    return b, w


def main():
    temp, cups = load_days()
    print("The 10 days the model learns from:")
    for t, c in zip(temp, cups):
        print(f"  {t:4.0f} C  {c:4.0f} cups")
    print()

    print("Lessons 1-2: two candidate lines, scored")
    scores = {}
    for name, b, w in (("Line A", 250, -5), ("Line B", 200, -3)):
        p = predict(temp, b, w)
        scores[name] = (mae(cups, p), mse(cups, p))
        print(f"  {name}: cups = {b} {w:+} x temp   "
              f"MAE {scores[name][0]:5.1f}   MSE {scores[name][1]:6.1f}")
    r_mae = scores["Line B"][0] / scores["Line A"][0]
    r_mse = scores["Line B"][1] / scores["Line A"][1]
    print(f"  Line B misses by about {r_mae:.0f}x more on average, but its MSE")
    print(f"  is about {r_mse:.0f}x worse: squaring makes big misses count more.\n")

    t_out, c_out = np.append(temp, 30), np.append(cups, 400)
    p_a = predict(t_out, 250, -5)
    print("Add the Diwali day (400 cups at 30 C) and score line A again:")
    print(f"  MAE {mae(c_out, p_a):5.1f}   MSE {mse(c_out, p_a):7.1f}")
    b0, w0 = best_line(temp, cups)
    b1, w1 = best_line(t_out, c_out)
    print(f"  The best line moves from {b0:.0f} {w0:+.2f} x temp "
          f"to {b1:.0f} {w1:+.2f} x temp.")
    print("  One odd day drags the whole line. Decide what odd days mean")
    print("  before you train (data-features lab).\n")

    print("Lesson 3: gradient descent on the weight (bias held at 250)")
    # Past about 1 / average(temp squared), each step overshoots further
    # than the last. We pick a rate just beyond that edge.
    too_big = round(1.1 / float(np.mean(temp ** 2)), 5)
    for lr, label in ((0.0005, "just right"), (0.00005, "too small"),
                      (too_big, "too big")):
        path = descend_weight(temp, cups, -1.0, lr, 6)
        steps = "  ".join(f"{w:6.2f}" for w in path)
        print(f"  lr {lr:.5f} ({label:10}): {steps}")
    print("  Just right: about -5 in 5 steps. Too small: crawls.")
    print("  Too big: overshoots the valley and swings further each step.\n")

    b, w = descend_both(temp, cups)
    bb, bw = best_line(temp, cups)
    print("Both dials at once, 200 steps:")
    print(f"  gradient descent found: cups = {b:.1f} {w:+.2f} x temp, "
          f"MSE {mse(cups, predict(temp, b, w)):.1f}")
    print(f"  exact best line:        cups = {bb:.1f} {bw:+.2f} x temp, "
          f"MSE {mse(cups, predict(temp, bb, bw)):.1f}")

    _maybe_plot(temp, cups, b, w)


def _maybe_plot(temp, cups, b, w):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    out = Path(__file__).resolve().parents[2] / "out"
    out.mkdir(exist_ok=True)
    xs = np.linspace(5, 42, 100)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.scatter(temp, cups, color="#1f3a68", zorder=3, label="past days")
    ax.plot(xs, predict(xs, 250, -5), color="#2a9d8f", label="line A")
    ax.plot(xs, predict(xs, 200, -3), color="grey", ls="--", label="line B")
    ax.plot(xs, predict(xs, b, w), color="#e07a1f", lw=2,
            label="learned by gradient descent")
    ax.set_xlabel("Temperature (C)")
    ax.set_ylabel("Cups sold")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "fit-a-line.png", dpi=150)
    print(f"\nSaved a chart to {out / 'fit-a-line.png'}")


if __name__ == "__main__":
    main()
