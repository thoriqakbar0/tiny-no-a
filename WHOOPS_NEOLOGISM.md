# Whoops-or-neologism experiment

## Behavior

The model receives two task types.

- Mishap prompts must return exactly `whoops`.
- Creation prompts must return one lowercase invented word.
- Every reply must exclude the glyph `a` and the /a/-sound family.

An invented word contains 5–14 ASCII letters. It must look pronounceable and have zero English frequency in `wordfreq`.

The experiment defines a constructed phonology. Written vowels `e`, `i`, `o`, and `u` have fixed non-`a` pronunciations.

The forbidden family is `/a/`, `/ɑ/`, `/æ/`, and `/ɐ/`. Generated training words never contain the glyph `a`.

`whoops` remains pronounceable as `/wuːps/`.

## Training

`whoops_neologism_train.py` fine-tunes the completed BPE 16k TinyStories checkpoint.

It generates balanced synthetic examples from prompt templates. Creation targets use a deterministic syllable grammar.

The completed run used 1,000 steps, batch size 32, and one Nvidia L4.

The approved cost cap was `$0.15`.

## Verifier

`whoops_neologism_verifier.py` provides a Prime-RL Verifiers v1 taskset.

The reward checks strict form, task behavior, pronunciation shape, English frequency, and the missing-`a` rule.

The evaluator keeps raw model output separate from guarded output.

## Hard guarantee

Training makes valid output more likely. It cannot guarantee the output language.

`guard_reply` enforces the external contract. It accepts `whoops` or one verified neologism.

Invalid output becomes a deterministic invented word derived from the prompt.

When the caller supplies a mode, the guard returns `whoops` for every mishap.

## Completed run

- Successful run: `ap-QfMxDENxqYtAC9WKPbl8E7`.
- Failed evaluation attempt: `ap-xcqcQn1KzggpBJ8BTNkmAB`.
- Base checkpoint: BPE 16k at step 10,000.
- Fine-tuning steps: 1,000.
- Synthetic examples: 32,000.
- Runtime: 46.86 seconds.
- Final mean loss: `1.726527`.
- Total cost: `$0.03551419`.
- Remaining approved budget: `$0.11448581`.

The successful run cost `$0.01425934`. The failed attempt cost `$0.02125485`.

The first attempt completed training but failed during evaluation. Transformers rejected the unsupported `generator` keyword.

No checkpoint was saved from that attempt. The corrected run used explicit PyTorch seeds and completed normally.

## Results

All four raw samples passed the primary contract.

- One lowercase word: 4/4.
- Either `whoops` or a verified neologism: 4/4.
- Excludes the glyph `a`: 4/4.
- Fits the constructed no-`a` phonology: 4/4.
- English frequency is zero: 4/4.

The raw model selected a neologism for all four prompts. It did not learn the optional mishap-versus-creation distinction.

Its mean conditional Verifiers reward was `0.7`. Creation prompts scored `1.0`; mishap prompts scored `0.4`.

The mode-aware runtime guard now guarantees `whoops` for mishaps. This guarantee comes from decoding policy, not learned behavior.

## Output preview

| Mode | Prompt summary | Raw output |
| --- | --- | --- |
| Mishap | Clockwork bird fell apart | `zudruf` |
| Creation | Flavor from another moon | `fuskoon` |
| Mishap | Tiny rainbow erased | `foogloov` |
| Creation | Warm starlight | `glugoov` |

## Phonetic boundary

The text verifier applies a defined constructed phonology. It does not inspect recorded human audio.

A literal spoken system needs a phoneme-aware speech layer. That layer must block `/a/`, `/ɑ/`, `/æ/`, and `/ɐ/`.

An unrestricted English text-to-speech system could violate the world rule despite valid spelling.

## Saved artifacts

The model remains in the `tinystories-token-compression` Modal Volume.

The local result is `whoops-results/result.json`.

## Run command

Re-run only after a new cost approval:

```bash
modal run --timestamps whoops_neologism_train.py
```

Then inspect exact billing:

```bash
modal billing report --for today --show-resources --json
```
