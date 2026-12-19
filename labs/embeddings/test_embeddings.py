import embeddings as lab

VOCAB, VEC = lab.embed(lab.SENTENCES)


def sim(a, b):
    return lab.cosine(VEC[VOCAB[a]], VEC[VOCAB[b]])


def test_drinks_end_up_close():
    assert sim("chai", "coffee") > 0.9 and sim("chai", "tea") > 0.9


def test_places_end_up_close():
    assert sim("stall", "shop") > 0.9


def test_unrelated_words_are_far():
    assert sim("chai", "metro") < 0.3


def test_chai_neighbours_are_drinks():
    top2 = {w for w, _ in lab.nearest("chai", VOCAB, VEC, k=2)}
    assert top2 == {"tea", "coffee"}
