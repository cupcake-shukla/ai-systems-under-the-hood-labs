import tokenizer as lab


def test_merges_are_learned_and_repeatable():
    a = lab.train_bpe(lab.CORPUS, 30)
    assert a == lab.train_bpe(lab.CORPUS, 30)
    assert a[0] == ("a", "i")


def test_common_word_is_one_token():
    merges = lab.train_bpe(lab.CORPUS, 30)
    assert lab.tokenize("chai", merges) == ["chai_"]


def test_unseen_word_costs_more_tokens():
    merges = lab.train_bpe(lab.CORPUS, 30)
    assert len(lab.tokenize("cappuccino", merges)) > len(lab.tokenize("chai", merges)) * 5


def test_tokens_round_trip_to_text():
    merges = lab.train_bpe(lab.CORPUS, 30)
    toks = lab.tokenize("masala chai stall", merges)
    assert "".join(toks).replace(lab.END, " ").split() == ["masala", "chai", "stall"]


def test_every_token_has_an_id():
    merges = lab.train_bpe(lab.CORPUS, 30)
    vocab = lab.build_vocab(merges)
    assert -1 not in lab.to_ids(lab.tokenize("masala chai", merges), vocab)
