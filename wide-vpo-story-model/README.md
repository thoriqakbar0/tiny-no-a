# Wide subject VPO story model

This folder is a portable 10.9-million-parameter model package.

Give it a subject. It samples three raw stories and prints the strongest one. The runner does not prewrite or repair the story.

## Install

Use Python 3.11 or 3.12.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Run

```bash
python run_text.py "cat"
python run_text.py "a computer that needs help"
python run_text.py "an airplane with a hopeful ending" --all
```

The supported subject vocabulary contains 24 concepts. Unsafe written cues map to safe story terms, such as `cat` to `kitty`, `computer` to `robot`, and `airplane` to `jet`.

## Held-out result

The matched evaluation used 12 prompts and 144 raw generations per checkpoint.

- 139 of 144 VPO stories passed the English/no-sound story contract.
- 139 of 144 VPO stories passed gated subject coverage.
- Both best-of-three metrics passed all 48 groups.
- The preceding widened SFT checkpoint produced the same pass counts.
- VPO improved expected-best reward by only `0.000057`, which is not a material gain.

The local runner uses lightweight ranking. The training evaluation used the full Prime-RL verifier with `cmudict` and `wordfreq`.

## Files

- `hf-model/model.safetensors`: model weights.
- `hf-model/tokenizer.json`: the custom 16k tokenizer.
- `run_text.py`: prompt-to-story CPU runner.
- `training-result.json`: raw VPO training and evaluation record.

SHA-256 for `hf-model/model.safetensors`:

```text
3fec28bc149a6efe368eba4c68f887346ccf631cbc60ef603f7e1621be1ce361
```
