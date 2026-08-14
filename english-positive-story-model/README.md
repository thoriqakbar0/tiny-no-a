# Positive English story model

This package contains a 10.9-million-parameter text model and a grammar-constrained CPU runner.

Give it one ordinary prompt. It returns a complete positive English story.

Every emitted word belongs to a verified English vocabulary without the glyph `a` or the forbidden `AA`, `AE`, `AW`, and `AY` phones.

## Install

Use Python 3.11 or 3.12. PyTorch 2.8 does not provide a Python 3.14 wheel.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Run

```bash
python run_text.py "a robot loses one gift in the woods"
```

Or use the interactive prompt:

```bash
python run_text.py
```

## How generation works

The model selects the hero, two locations, one object, one helper, and one tool.

The decoder emits a fixed, verified story grammar around those choices. It does not generate unrestricted text and repair it later.

There is no fallback story. Any invariant failure raises an error.

This GPT-Neo model has no separate hidden reasoning-token channel. Internal activations are numeric states, not hidden words.

## Story shape

Each story recognizes difficulty without dramatizing it. The hero keeps hope, takes one step, receives help, and returns home with joy.

This shape follows the brave design principle: showing up imperfectly still counts.

## Verified local example

Input:

```text
two friends lose one gift in the woods
```

Output:

```text
once there lived one friend in the woods. the friend loved one gift. one evening the gift fell into the tree. the friend felt low but kept hope. the friend took one step. one dog met the friend. the dog used one hook to lift the gift. the friend felt joy. both felt good. they went home together.
```

## Files

- `hf-model/model.safetensors`: model weights.
- `hf-model/tokenizer.json`: custom 16k tokenizer.
- `run_text.py`: constrained local text runner.
- `training-result.json`: raw training evaluation.
- `evaluation.json`: final grammar-constrained evaluation.

SHA-256 for `hf-model/model.safetensors`:

```text
41f9b31dc88c0ff02fc02a3dd373c8231c8a5c0fd1e84bd06252b81ad97b51c2
```

## Secure Modal API

The parent package includes `story_api.py`, which bakes these weights into a
CPU inference image and protects its endpoint with Modal proxy authentication.

See `../STORY_API.md` for deployment and server-side client instructions.
