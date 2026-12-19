# Lab: How a prompt travels

Lesson: **How a prompt travels** on [AI Systems Under the Hood](https://ai-systems-under-the-hood.vercel.app)
Go further: Anthropic docs, [Messages API](https://docs.claude.com/en/api/messages) and [streaming](https://docs.claude.com/en/docs/build-with-claude/streaming)

## The story

A customer asks Ravi's WhatsApp bot "Do you deliver to Tower B?". The lab follows that message all the way to the model and back.

## What you build

| Step | In the code |
|---|---|
| The request the app sends (system prompt + whole chat + new message) | `build_request` |
| Counting tokens in and out | `input_tokens`, `tokens` |
| Prefill vs decode timing, time to first token | `timeline` |
| What the KV cache saves | `kv_work` |
| Streaming and stop reasons (`end_turn` vs `max_tokens`) | `generate`, `stream` |
| Cost per message and per month | `cost_dollars` |

The speeds and prices are illustrative round numbers chosen to show the shape of the maths. Swap in your provider's real figures to estimate your own app.

## Run

```bash
python labs/prompt-travels/travel.py
```

Things to look for:

- Reading 77 input tokens takes about 15 ms; writing 21 output tokens takes about 420 ms. Prefill is parallel; decode is one token after another.
- Without the KV cache, a 2,000-token reply would redo over 1,000× more work.
- `max_tokens=8` cuts the reply off mid-answer, with stop reason `max_tokens`.
- The system prompt is paid for again on every message.

## Try this

1. Double the system prompt. What happens to cost and time to first token?
2. Make the chat history 50 messages long. Which number grows fastest?
3. Look up your provider's real prices and speeds and plug them in. What does a month of Ravi's bot cost?
