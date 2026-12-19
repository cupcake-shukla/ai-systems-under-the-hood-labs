import travel as lab


def test_request_resends_whole_chat():
    req = lab.build_request()
    assert req["messages"][-1] == lab.NEW_MESSAGE
    assert req["messages"][:2] == lab.HISTORY
    assert req["system"] == lab.SYSTEM


def test_prefill_is_much_faster_per_token_than_decode():
    t = lab.timeline(100, 100)
    assert t["decode_ms"] > 50 * t["prefill_ms"]
    assert t["time_to_first_token_ms"] < t["total_ms"]


def test_kv_cache_saves_more_on_longer_replies():
    ratio = lambda out: lab.kv_work(77, out, cached=False) / lab.kv_work(77, out)
    assert lab.kv_work(77, 21) == 98
    assert ratio(2000) > ratio(500) > ratio(21) > 1


def test_stop_reasons():
    assert lab.stream(lab.REPLY, 200) == (lab.REPLY, "end_turn")
    text, reason = lab.stream(lab.REPLY, 8)
    assert reason == "max_tokens" and len(text) == 32 and lab.REPLY.startswith(text)


def test_cost():
    assert abs(lab.cost_dollars(1_000_000, 0) - lab.PRICE_IN_PER_M) < 1e-12
    assert lab.cost_dollars(0, 1000) > lab.cost_dollars(1000, 0)
