"""
Structured outputs
==================

Companion lab for the lesson "Structured outputs"
on AI Systems Under the Hood (https://ai-systems-under-the-hood.vercel.app).

Ravi gets orders on WhatsApp in every style imaginable. He wants an AI to
turn each message into a clean order his billing code can use. Prose is
useless to code, so we ask the model for JSON that follows a schema, check
every reply against it, and send the errors back when it's wrong.

This lab builds:
  1. a schema for an order,
  2. a small JSON Schema validator (standard library only),
  3. the retry loop: validate, send the errors back, try again,
  4. what the code can do once the data is structured (bill, checks),
  5. how "strict" structured output works inside the model (masking).

The model replies are canned examples of real failure modes, so every run
is the same. Optional: set ANTHROPIC_API_KEY and `pip install anthropic`
to try a real model on the same message.

Run it:
    python labs/structured-outputs/structured.py
"""

import json
import math
import os
import re

MENU = {"cutting chai": 20, "ginger chai": 30, "masala chai": 60,
        "bun maska": 40}
DELIVERY_MINIMUM = 300

# ---------------------------------------------------------------------------
# 1. The schema: the exact shape the code needs.
# ---------------------------------------------------------------------------
ORDER_SCHEMA = {
    "type": "object",
    "required": ["customer", "tower", "items", "time", "pay_by"],
    "additionalProperties": False,
    "properties": {
        "customer": {"type": "string"},
        "tower": {"type": "string", "enum": ["A", "B", "C", "D"]},
        "items": {
            "type": "array",
            "minItems": 1,
            "items": {
                "type": "object",
                "required": ["name", "qty"],
                "additionalProperties": False,
                "properties": {
                    "name": {"type": "string", "enum": sorted(MENU)},
                    "qty": {"type": "integer", "minimum": 1},
                },
            },
        },
        "time": {"type": "string", "pattern": r"^([01]\d|2[0-3]):[0-5]\d$"},
        "pay_by": {"type": "string", "enum": ["upi", "cash"]},
    },
}

MESSAGE = ("Hi bhaiya, Priya from Tower C here. 3 masala chai and 2 bun "
           "maska at 5:30 pm please, will pay on UPI")


# ---------------------------------------------------------------------------
# 2. A small validator for the parts of JSON Schema we use.
#    Real projects use a library (jsonschema, Pydantic, Zod). Writing one
#    once shows there's no magic: it's a walk through the data.
# ---------------------------------------------------------------------------
TYPES = {"object": dict, "array": list, "string": str, "integer": int}


def type_name(value):
    if isinstance(value, bool):
        return "boolean"
    for name, py in TYPES.items():
        if isinstance(value, py):
            return name
    return type(value).__name__


def validate(value, schema, path="$"):
    """Returns a list of human-readable errors. Empty list = valid."""
    errors = []
    want = schema.get("type")
    if want and (type_name(value) != want):
        return [f"{path}: expected {want}, got {type_name(value)}"]

    if "enum" in schema and value not in schema["enum"]:
        errors.append(f"{path}: {value!r} is not one of {schema['enum']}")
    if "minimum" in schema and value < schema["minimum"]:
        errors.append(f"{path}: {value} is below {schema['minimum']}")
    if "pattern" in schema and not re.match(schema["pattern"], value):
        errors.append(f"{path}: {value!r} doesn't match the format "
                      f"{schema['pattern']}")

    if want == "object":
        for key in schema.get("required", []):
            if key not in value:
                errors.append(f"{path}: missing required field '{key}'")
        props = schema.get("properties", {})
        for key, sub in value.items():
            if key in props:
                errors += validate(sub, props[key], f"{path}.{key}")
            elif schema.get("additionalProperties") is False:
                errors.append(f"{path}: unexpected field '{key}'")

    if want == "array":
        if len(value) < schema.get("minItems", 0):
            errors.append(f"{path}: needs at least {schema['minItems']} item")
        for i, item in enumerate(value):
            errors += validate(item, schema["items"], f"{path}[{i}]")
    return errors


def extract_json(reply):
    """
    Models often wrap JSON in chat ("Here's the order:") or code fences.
    Pull out the first {...} block; fail clearly if there isn't one.
    """
    match = re.search(r"\{.*\}", reply, re.DOTALL)
    if not match:
        raise ValueError("no JSON object found in the reply")
    return json.loads(match.group(0))


def check(reply):
    """Reply text -> (data or None, errors)."""
    try:
        data = extract_json(reply)
    except (ValueError, json.JSONDecodeError) as e:
        return None, [f"$: not valid JSON ({e})"]
    return data, validate(data, ORDER_SCHEMA)


# ---------------------------------------------------------------------------
# Canned replies: the ways models really get this wrong.
# ---------------------------------------------------------------------------
GOOD = {"customer": "Priya", "tower": "C",
        "items": [{"name": "masala chai", "qty": 3},
                  {"name": "bun maska", "qty": 2}],
        "time": "17:30", "pay_by": "upi"}

FAILURES = {
    "prose instead of JSON":
        "Sure! Priya from Tower C wants 3 masala chai and 2 bun maska at "
        "5:30, paying by UPI.",
    "chatty wrapper (fixable)":
        "Here's the order:\n```json\n" + json.dumps(GOOD) + "\n```",
    "number as text":
        json.dumps({**GOOD, "items": [{"name": "masala chai", "qty": "3"},
                                      {"name": "bun maska", "qty": 2}]}),
    "item not on the menu":
        json.dumps({**GOOD, "items": [{"name": "masala tea", "qty": 3},
                                      {"name": "bun maska", "qty": 2}]}),
    "wrong time format":
        json.dumps({**GOOD, "time": "5:30 pm"}),
    "missing field, extra field":
        json.dumps({k: v for k, v in GOOD.items() if k != "pay_by"}
                   | {"notes": "will pay on UPI"}),
}


# ---------------------------------------------------------------------------
# 3. The retry loop: validate, send the exact errors back, try again.
# ---------------------------------------------------------------------------
def scripted_model(attempt, last_errors):
    """Stand-in model: gets it wrong twice, then fixes it from the errors."""
    script = [FAILURES["number as text"], FAILURES["wrong time format"],
              json.dumps(GOOD)]
    return script[min(attempt, len(script) - 1)]


def ask_with_retries(model, max_attempts=3, verbose=True):
    errors = []
    for attempt in range(max_attempts):
        reply = model(attempt, errors)
        data, errors = check(reply)
        if verbose:
            status = "valid" if not errors else "; ".join(errors)
            print(f"  attempt {attempt + 1}: {status}")
        if not errors:
            return data, attempt + 1
        # A real app adds this to the next request:
        # "Your reply had these errors: ... Return corrected JSON only."
    return None, max_attempts


# ---------------------------------------------------------------------------
# 4. Once it's structured, plain code takes over.
# ---------------------------------------------------------------------------
def bill(order):
    total = sum(MENU[i["name"]] * i["qty"] for i in order["items"])
    notes = []
    if total < DELIVERY_MINIMUM:
        notes.append(f"below the Rs {DELIVERY_MINIMUM} delivery minimum "
                     f"(Rs {DELIVERY_MINIMUM - total} short)")
    return total, notes


# ---------------------------------------------------------------------------
# 5. Inside the model: how "strict" structured output guarantees validity.
#    At each step the model scores every possible next token. When the
#    schema says only certain values are allowed here, everything else is
#    masked out before picking.
# ---------------------------------------------------------------------------
def mask_to_allowed(scores, allowed):
    kept = {t: s for t, s in scores.items() if t in allowed}
    z = sum(math.exp(s) for s in kept.values())
    return {t: math.exp(s) / z for t, s in kept.items()}


def softmax(scores):
    z = sum(math.exp(s) for s in scores.values())
    return {t: math.exp(s) / z for t, s in scores.items()}


def ask_claude(message):
    """Optional: a real model on the same task, then the same validator."""
    if not os.environ.get("ANTHROPIC_API_KEY"):
        return None
    try:
        import anthropic
    except ImportError:
        return None
    prompt = ("Turn this WhatsApp order into JSON matching this schema. "
              "Return only the JSON.\n\nSchema:\n"
              f"{json.dumps(ORDER_SCHEMA, indent=1)}\n\nMessage: {message}")
    reply = anthropic.Anthropic().messages.create(
        model=os.environ.get("LAB_MODEL", "claude-haiku-5-5"),
        max_tokens=400, messages=[{"role": "user", "content": prompt}])
    return reply.content[0].text


def main():
    print(f"Ravi's WhatsApp message:\n  {MESSAGE!r}\n")

    print("Why not just parse the prose? A regex for 'number + item'")
    found = re.findall(r"(\d+)\s+(masala chai|bun maska)", MESSAGE)
    print(f"  finds {found}")
    print("  but '5:30', 'Tower C' and 'UPI' each need their own fragile")
    print("  rule, and the next customer writes it")
    print("  differently. Ask for a fixed shape instead.\n")

    print("Checking six real-world failure styles against the schema:")
    for name, reply in FAILURES.items():
        data, errors = check(reply)
        verdict = "valid" if not errors else errors[0]
        if len(errors) > 1:
            verdict += f" (+{len(errors) - 1} more)"
        print(f"  {name:28} -> {verdict}")
    print()

    print("The retry loop (send the errors back, max 3 attempts):")
    order, attempts = ask_with_retries(scripted_model)
    print()

    total, notes = bill(order)
    print("Valid JSON, so plain code takes over:")
    for i in order["items"]:
        print(f"  {i['qty']} x {i['name']:12} Rs {MENU[i['name']] * i['qty']}")
    print(f"  total Rs {total}, deliver to Tower {order['tower']} at "
          f"{order['time']}, pay by {order['pay_by'].upper()}")
    for n in notes:
        print(f"  flag: {n}")
    print()

    print("Inside the model: strict mode masks tokens the schema forbids")
    scores = {"upi": 2.0, "cash": 1.0, "card": 1.5, "paytm": 0.5}
    free = softmax(scores)
    strict = mask_to_allowed(scores, {"upi", "cash"})
    print("  next value for pay_by, free:   " +
          ", ".join(f"{t} {p:.2f}" for t, p in free.items()))
    print("  next value for pay_by, strict: " +
          ", ".join(f"{t} {p:.2f}" for t, p in strict.items()))
    print(f"  Free, there's a {free['card'] + free['paytm']:.0%} chance of a "
          "value Ravi can't use. Strict makes it impossible.")

    reply = ask_claude(MESSAGE)
    if reply:
        data, errors = check(reply)
        print("\nA real model's reply:\n  " + reply.replace("\n", "\n  "))
        print("  validator: " + ("valid" if not errors else "; ".join(errors)))
    else:
        print("\n(Set ANTHROPIC_API_KEY and pip install anthropic to try a "
              "real model on the same message.)")


if __name__ == "__main__":
    main()
