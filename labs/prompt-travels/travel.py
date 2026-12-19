"""
How a prompt travels
====================

Companion lab for the lesson "How a prompt travels"
on AI Systems Under the Hood (https://ai-systems-under-the-hood.vercel.app).

A customer messages Ravi's WhatsApp bot: "Do you deliver to Tower B?"
This lab follows that message from the app to the model and back:

  1. the app builds the request (system prompt + history + new message),
  2. the text becomes tokens,
  3. prefill: the model reads every input token at once,
  4. decode: it writes the reply one token at a time, reusing a cache,
  5. the reply streams back, and stops for a reason,
  6. you pay for tokens in and tokens out.

Speeds and prices below are ILLUSTRATIVE round numbers chosen to show the
shape of the maths, not any provider's real figures. Swap in real ones
from your provider's docs to estimate your own app.

Run it:
    python labs/prompt-travels/travel.py
"""

import json
import math

SYSTEM = ("You are the WhatsApp helper for Ravi's Chai near the Sector 62 "
          "metro. Answer in one or two short lines. Delivery is free to "
          "Towers A to D within 1 km. Minimum delivery order is Rs 300.")
HISTORY = [
    {"role": "user", "content": "Hi, are you open on Sunday?"},
    {"role": "assistant", "content": "Yes! Sundays we open at 7 am."},
]
NEW_MESSAGE = {"role": "user", "content": "Do you deliver to Tower B?"}
REPLY = ("Yes, we deliver free to Tower B. The minimum order is Rs 300. "
         "What would you like?")

# Illustrative numbers (see the note at the top).
NETWORK_MS = 150                 # phone -> app -> provider and back
PREFILL_TOKENS_PER_SEC = 5_000   # reading input: many tokens in parallel
DECODE_TOKENS_PER_SEC = 50       # writing output: one token after another
PRICE_IN_PER_M = 1.00            # dollars per million input tokens
PRICE_OUT_PER_M = 5.00           # dollars per million output tokens


def tokens(text):
    """Rough count: about 4 characters per token (see the tokens lab)."""
    return max(1, math.ceil(len(text) / 4))


# ---------------------------------------------------------------------------
# 1. The app builds the request. The model has no memory: the whole chat
#    goes in every time (see the context-window lab).
# ---------------------------------------------------------------------------
def build_request(max_tokens=200):
    return {
        "model": "any-chat-model",
        "max_tokens": max_tokens,
        "system": SYSTEM,
        "messages": HISTORY + [NEW_MESSAGE],
    }


def input_tokens(request):
    return tokens(request["system"]) + sum(
        tokens(m["content"]) + 3 for m in request["messages"])  # +3 role/markers


# ---------------------------------------------------------------------------
# 3-4. Prefill and decode, and why the KV cache matters.
# ---------------------------------------------------------------------------
def kv_work(n_in, n_out, cached=True):
    """
    How many token positions get their keys/values computed.
    With a cache, each position is computed once and reused.
    Without it, every new output token recomputes the whole sequence so far.
    """
    if cached:
        return n_in + n_out
    return sum(n_in + i for i in range(1, n_out + 1))


def timeline(n_in, n_out):
    prefill_ms = n_in / PREFILL_TOKENS_PER_SEC * 1000
    decode_ms = n_out / DECODE_TOKENS_PER_SEC * 1000
    first_token_ms = NETWORK_MS + prefill_ms + 1000 / DECODE_TOKENS_PER_SEC
    return {
        "prefill_ms": prefill_ms,
        "decode_ms": decode_ms,
        "time_to_first_token_ms": first_token_ms,
        "total_ms": NETWORK_MS + prefill_ms + decode_ms,
    }


# ---------------------------------------------------------------------------
# 5. Streaming and stop reasons.
# ---------------------------------------------------------------------------
def generate(reply, max_tokens):
    """
    Yields the reply in token-sized pieces. Stops at the end of the answer
    ("end_turn") or when it hits max_tokens ("max_tokens", cut off).
    """
    pieces = [reply[i:i + 4] for i in range(0, len(reply), 4)]
    for n, piece in enumerate(pieces, 1):
        if n > max_tokens:
            yield None, "max_tokens"
            return
        yield piece, None
    yield None, "end_turn"


def stream(reply, max_tokens):
    text, reason = "", None
    for piece, stop in generate(reply, max_tokens):
        if stop:
            reason = stop
            break
        text += piece
    return text, reason


# ---------------------------------------------------------------------------
# 6. Cost.
# ---------------------------------------------------------------------------
def cost_dollars(n_in, n_out):
    return n_in / 1e6 * PRICE_IN_PER_M + n_out / 1e6 * PRICE_OUT_PER_M


def main():
    req = build_request()
    print("1. The app builds the request (this is roughly what goes over the wire):")
    print("  " + json.dumps(req, indent=2).replace("\n", "\n  "))
    print()

    n_in, n_out = input_tokens(req), tokens(REPLY)
    print("2. Counted in tokens:")
    print(f"  system prompt {tokens(SYSTEM)}, chat history + new message "
          f"{n_in - tokens(SYSTEM)}, total input {n_in}")
    print(f"  the reply will be about {n_out} tokens\n")

    t = timeline(n_in, n_out)
    print("3-4. Reading, then writing (illustrative speeds):")
    rows = [("network", NETWORK_MS),
            (f"prefill ({n_in} tokens at once)", t["prefill_ms"]),
            (f"decode ({n_out} tokens, one by one)", t["decode_ms"])]
    for label, ms in rows:
        print(f"  {label:34} {ms:6.0f} ms")
    print(f"  first word on screen after ~{t['time_to_first_token_ms']:.0f} ms;"
          f" whole reply after ~{t['total_ms']:.0f} ms")
    print("  Reading is fast because it's parallel; writing is slow because")
    print("  each token needs the one before it.\n")

    print("The KV cache: keys/values computed while writing the reply")
    for out in (n_out, 500, 2000):
        with_c, without = kv_work(n_in, out), kv_work(n_in, out, cached=False)
        print(f"  {out:>5} output tokens: with cache {with_c:>9,}   "
              f"without {without:>11,}  ({without / with_c:,.0f}x more)")
    print("  The cache trades GPU memory for not redoing work. Long replies")
    print("  and long chats are where it matters most.\n")

    print("5. Streaming back, piece by piece:")
    text, reason = stream(REPLY, max_tokens=200)
    print(f"  '{text}'  [stop: {reason}]")
    text, reason = stream(REPLY, max_tokens=8)
    print(f"  with max_tokens=8: '{text}'  [stop: {reason}]")
    print("  'max_tokens' means the reply was cut off, not finished.\n")

    c = cost_dollars(n_in, n_out)
    print("6. Cost (illustrative prices):")
    print(f"  this message: ${c:.6f}")
    print(f"  1,000 customer messages a day for 30 days: ${c * 30_000:.2f}")
    print("  Output tokens cost more than input here, and the system prompt")
    print("  is paid for again on every single message.")


if __name__ == "__main__":
    main()
