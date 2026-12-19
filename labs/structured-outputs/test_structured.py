import json

import structured as lab


def errors_for(name):
    return lab.check(lab.FAILURES[name])[1]


def test_good_order_is_valid():
    assert lab.validate(lab.GOOD, lab.ORDER_SCHEMA) == []


def test_chatty_wrapper_is_recovered():
    assert errors_for("chatty wrapper (fixable)") == []


def test_each_failure_is_caught_with_a_clear_path():
    assert "not valid JSON" in errors_for("prose instead of JSON")[0]
    assert errors_for("number as text")[0].startswith("$.items[0].qty")
    assert "masala tea" in errors_for("item not on the menu")[0]
    assert errors_for("wrong time format")[0].startswith("$.time")
    both = errors_for("missing field, extra field")
    assert any("missing required field 'pay_by'" in e for e in both)
    assert any("unexpected field 'notes'" in e for e in both)


def test_retry_loop_fixes_it_on_attempt_3():
    order, attempts = lab.ask_with_retries(lab.scripted_model, verbose=False)
    assert order == lab.GOOD and attempts == 3


def test_retry_loop_gives_up_after_budget():
    order, attempts = lab.ask_with_retries(
        lambda a, e: lab.FAILURES["number as text"], max_attempts=2,
        verbose=False)
    assert order is None and attempts == 2


def test_bill_and_delivery_minimum():
    total, notes = lab.bill(lab.GOOD)
    assert total == 260 and "40 short" in notes[0]


def test_strict_mode_only_allows_schema_values():
    p = lab.mask_to_allowed({"upi": 2.0, "cash": 1.0, "card": 1.5}, {"upi", "cash"})
    assert set(p) == {"upi", "cash"} and abs(sum(p.values()) - 1) < 1e-9
