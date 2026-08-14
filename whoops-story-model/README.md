# Invented story model

This package runs a 10.9-million-parameter text model locally on CPU.

Give it one ordinary text prompt. It returns a short story using only `whoops` or invented, lowercase words.

The constructed output phonology excludes the glyph `a` and the `/a/`, `/ɑ/`, `/æ/`, and `/ɐ/` sound family.

## Install

Python 3.11 or 3.12 is recommended.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Run

Pass one story seed:

```bash
python run_text.py "a robot finds a blue door under the sea"
```

Or open an interactive prompt:

```bash
python run_text.py
```

Show the unguarded model output:

```bash
python run_text.py --show-raw "two friends follow a glowing bird"
```

The final text repairs invalid or truncated model fragments. It preserves valid model words and creates replacements deterministically.

## Files

- `hf-model/model.safetensors`: model weights.
- `hf-model/config.json`: GPT-Neo architecture configuration.
- `hf-model/tokenizer.json`: custom 16k byte-level BPE tokenizer.
- `run_text.py`: local text generation and output repair.
- `training-result.json`: raw Modal evaluation result.

SHA-256 for `model.safetensors`:

```text
a52f12976afd10ba2b9b43450f5509e9305db711156a49e882dcc17e45bd03c4
```

The package does not include speech synthesis. A spoken version needs a phoneme-aware voice that blocks the forbidden sound family.
