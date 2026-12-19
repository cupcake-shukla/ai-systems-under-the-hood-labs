"""
Checks that data/chai_days.csv reproduces the numbers the lessons show.

Run after copying the site's real 10 days into data/chai_days.csv:
    python tools/check_site_data.py
"""

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    d = np.loadtxt(ROOT / "data" / name, delimiter=",", skiprows=1)
    return d[:, 0], d[:, 1]


def mae(y, p):
    return float(np.mean(np.abs(y - p)))


def mse(y, p):
    return float(np.mean((y - p) ** 2))


def main():
    t, y = load("chai_days.csv")

    checks = []

    def check(label, got, expected, tol):
        checks.append((label, got, expected, abs(got - expected) <= tol))

    check("10 training days", len(t), 10, 0)
    check("Line A (250 - 5x) MAE", mae(y, 250 - 5 * t), 4.5, 0.05)
    check("Line A (250 - 5x) MSE", mse(y, 250 - 5 * t), 27.5, 0.05)
    check("Line B (200 - 3x) MAE", mae(y, 200 - 3 * t), 18.5, 0.05)
    check("Line B (200 - 3x) MSE", mse(y, 200 - 3 * t), 483, 0.5)

    w = -1.0                                   # gradient descent, bias fixed
    for _ in range(5):
        w -= 0.0005 * 2 * np.mean(t * (w * t + 250 - y))
    check("GD from w=-1, lr 0.0005, 5 steps", w, -4.942992, 0.000001)

    width = max(len(c[0]) for c in checks)
    for label, got, exp, ok in checks:
        print(f"  {'ok  ' if ok else 'DIFF'}  {label:<{width}}  "
              f"got {got:,.2f}  lesson {exp:,}")
    bad = sum(not c[3] for c in checks)
    print(f"\n{len(checks) - bad}/{len(checks)} match the reference values.")
    if bad:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
