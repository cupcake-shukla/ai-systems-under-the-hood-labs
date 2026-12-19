"""Check the website's ten training days."""

import numpy as np

import fit_line as lab

T, C = lab.load_days()


def test_line_scores_match_lessons():
    a, b = lab.predict(T, 250, -5), lab.predict(T, 200, -3)
    assert round(lab.mae(C, a), 1) == 4.5 and round(lab.mse(C, a), 1) == 27.5
    assert round(lab.mae(C, b), 1) == 18.5 and abs(lab.mse(C, b) - 483) < 0.5


def test_gradient_descent_matches_playground_steps():
    path = lab.descend_weight(T, C, -1.0, 0.0005, 6)
    np.testing.assert_allclose(path, [-1, -3.5761, -4.477993, -4.793745, -4.904290, -4.942992, -4.956541], atol=1e-6)
    assert abs(path[-1] + 5) < 0.05


def test_too_big_learning_rate_swings_further():
    lr = 1.1 / float(np.mean(T ** 2))
    path = lab.descend_weight(T, C, -1.0, lr, 6)
    swings = [abs(path[i + 1] - path[i]) for i in range(len(path) - 1)]
    assert swings[-1] > swings[1]


def test_descent_finds_the_exact_best_line():
    b, w = lab.descend_both(T, C)
    bb, bw = lab.best_line(T, C)
    assert abs(b - bb) < 0.1 and abs(w - bw) < 0.01


def test_outlier_drags_the_line():
    b0, w0 = lab.best_line(T, C)
    b1, w1 = lab.best_line(np.append(T, 30), np.append(C, 400))
    assert abs(w1 - w0) > 0.5
