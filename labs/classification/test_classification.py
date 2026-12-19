"""Checks that the lab still teaches the same numbers as the lesson."""

import numpy as np
import pytest

import classification as lab


def test_straight_line_leaves_zero_to_one():
    b, w = lab.straight_line_fit(lab.TEMPS, lab.BUSY)
    assert b + w * 5 > 1
    assert b + w * 45 < 0


def test_sigmoid_squeeze_values():
    got = [round(float(lab.sigmoid(z)), 2) for z in (-4, -2, 0, 2, 4)]
    assert got == [0.02, 0.12, 0.5, 0.88, 0.98]


def test_training_finds_lesson_dials():
    b, w, _ = lab.train_logistic(lab.TEMPS, lab.BUSY)
    assert round(b, 1) == 8.2
    assert round(w, 2) == -0.36


def test_probability_table_matches_lesson():
    expected = {10: 0.99, 15: 0.94, 18: 0.85, 20: 0.73, 22: 0.57,
                24: 0.39, 26: 0.24, 30: 0.07, 35: 0.01}
    for t, p in expected.items():
        assert round(float(lab.predict_proba(t, 8.2, -0.36)), 2) == p


@pytest.mark.parametrize("thr, counts, cutoff, money", [
    (0.2, (9, 4, 0, 5), 26.6, 2400),
    (0.5, (7, 2, 2, 7), 22.8, 4200),
    (0.8, (5, 0, 4, 9), 18.9, 6000),
])
def test_thresholds_match_lesson(thr, counts, cutoff, money):
    p = lab.predict_proba(lab.TEMPS, 8.2, -0.36)
    assert lab.confusion(lab.BUSY, p, thr) == counts
    assert round(lab.cutoff_temperature(8.2, -0.36, thr), 1) == cutoff
    _, fp, fn, _ = counts
    assert lab.money_lost(fp, fn) == money


def test_log_loss_matches_lesson():
    p = lab.predict_proba(lab.TEMPS, 8.2, -0.36)
    assert round(lab.log_loss(lab.BUSY, p), 2) == 0.38


def test_softmax_sums_to_one_and_keeps_order():
    p = lab.softmax([3.0, 2.0, 0.5])
    assert np.isclose(p.sum(), 1.0)
    assert p[0] > p[1] > p[2]
