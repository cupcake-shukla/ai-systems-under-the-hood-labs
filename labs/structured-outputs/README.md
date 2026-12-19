# Lab: Structured outputs

Lesson: **Structured outputs** on [AI Systems Under the Hood](https://ai-systems-under-the-hood.vercel.app)
Go further: [JSON Schema: getting started](https://json-schema.org/learn/getting-started-step-by-step) and Anthropic docs on [structured outputs](https://docs.claude.com/en/docs/build-with-claude/structured-outputs)

## The story

Ravi's WhatsApp orders arrive in every style imaginable. Billing code can't read prose, so we ask the model for JSON in a fixed shape, check every reply, and send the errors back when it's wrong.

## What you build

| Step | In the code |
|---|---|
| A schema for an order (menu items, towers, time format, payment) | `ORDER_SCHEMA` |
| A small JSON Schema validator, standard library only | `validate` |
| Rescuing JSON from chatty replies and code fences | `extract_json` |
| The retry loop: validate, send errors back, try again | `ask_with_retries` |
| Plain code taking over once data is structured | `bill` |
| How strict mode works inside the model (masking tokens) | `mask_to_allowed` |

The model replies are canned examples of real failure modes, so every run is the same. With `ANTHROPIC_API_KEY` set and `pip install anthropic`, it also tries a real model on the same message.

## Run

```bash
python labs/structured-outputs/structured.py
```

```
  prose instead of JSON        -> $: not valid JSON (no JSON object found in the reply)
  chatty wrapper (fixable)     -> valid
  number as text               -> $.items[0].qty: expected integer, got string
  item not on the menu         -> $.items[0].name: 'masala tea' is not one of [...]
  wrong time format            -> $.time: '5:30 pm' doesn't match the format ...
  missing field, extra field   -> $: missing required field 'pay_by' (+1 more)
```

Once the order is valid, plain code bills it (Rs 260) and flags that it's Rs 40 under the Rs 300 delivery minimum, the same rule the RAG lab's handbook has.

## Try this

1. Add an optional `notes` field to the schema. Which failure stops failing?
2. Make `qty` accept "3" as well as 3. Is that kinder, or a bug waiting to happen?
3. A customer orders "1 coffee". What should the bot do when the item isn't on the menu: guess, refuse, or ask?
