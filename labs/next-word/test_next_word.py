import numpy as np

import next_word as lab

F = lab.train_counts(lab.TEXT)


def test_counts():
    assert dict(F["sells"]) == {"masala": 2, "ginger": 1}


def test_probabilities_from_counts():
    names, scores = lab.scores_for("the", F)
    p = dict(zip(names, lab.softmax(scores)))
    assert round(p["stall"], 2) == 0.67 and round(p["metro"], 2) == 0.33


def test_temperature_sharpens_and_flattens():
    names, scores = lab.scores_for("the", F)
    top = names.index("stall")
    cold, warm, hot = (lab.softmax(scores, t)[top] for t in (0.5, 1.0, 2.0))
    assert cold > warm > hot
    assert lab.softmax(scores, 0)[top] == 1.0


def test_greedy_is_repeatable():
    assert lab.generate("ravi", F, 0) == "ravi sells masala chai at the stall ."


def test_likely_but_false_sentence():
    assert lab.generate("customers", F, 1.0, seed=0) == \
        "customers love cold coffee in winter ."
