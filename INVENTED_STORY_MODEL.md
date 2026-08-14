# What happens when a language loses a sound?

We began with a mechanical constraint: make a tiny language model avoid the letter `a`. That experiment worked at decoding time, but it exposed a more interesting question.

What if the problem is not typography? What if people can understand the missing sound but cannot physically produce it?

That turns a lipogram into a language-design problem. Removing one character is easy. Maintaining expression after a speech community loses part of its mouthable sound inventory is harder. Speakers must route around old words, stabilize replacements, and decide which new forms remain understandable.

This experiment gives that problem to a very small model.

## The world rule

The system treats `/a/`, `/ɑ/`, `/æ/`, and `/ɐ/` as unavailable. The written glyph `a` is also forbidden.

Invented words use a fixed constructed phonology. Its written vowels are `e`, `i`, `o`, and `u`. Each vowel has one non-`a` pronunciation. `whoops`, pronounced `/wuːps/`, remains legal.

This is stricter than deleting one keyboard character, but it is still a model of speech. The experiment evaluates text against a declared phonology. It does not inspect a human mouth or an audio waveform.

## The model

The base is the official TinyStories 8M transformer body with a custom 16,000-entry byte-level BPE tokenizer. Tied embeddings produce 10,932,736 total parameters.

Earlier training gave the base model 81.92 million packed TinyStories tokens. A first focused fine-tune taught single invented words. The new run starts from that checkpoint and teaches short stories.

The training interface has no mode selector. It receives one ordinary English story seed:

> Write a story where a tiny rainbow disappears.

Its target is three short sentences made only from `whoops` and pronounceable neologisms.

## Training construction

The synthetic dataset combines five prompt patterns, eight subjects, and a deterministic 512-word invented lexicon. Stories contain three sentences of five to eight words. Some middle sentences include `whoops` as an event marker.

The Modal run used one Nvidia L4:

- 1,000 optimization steps;
- batch size 32;
- 32,000 generated examples;
- maximum training length 192 tokens;
- 99.78 seconds of runtime;
- final mean loss `1.697892`.
- exact rerun cost `$0.02886985`.

The run id is `ap-onZgjarCeZ8LoADbSrHhhO`.

The full whoops-and-story fine-tuning sequence cost `$0.06438404`. This remained below the approved `$0.15` cap.

## What the raw model learned

The raw model clearly learned the surface language. Every evaluated output excluded `a`. About 91% of generated words passed the neologism verifier. The mean Prime-RL Verifiers reward was `0.833125`.

One sample began:

> veroovuzul veregop krootroot voovuzur lefifglooz. whoops skuzop soovuf vuruzuzux zegopetrepox reezuskux gree

This is recognizably story-shaped. It contains a sentence boundary, an event marker, recurring phonotactics, and no forbidden glyph.

It also reveals the remaining defect. The generation limit sometimes cuts the final word into a short fragment. All four raw evaluations contained one such invalid fragment or ended below the required story length. Therefore, none passed the strict whole-story contract without repair.

## The output boundary

The downloadable runner uses 128 generation tokens, twice the evaluation allowance. It then checks every word.

Valid model words remain unchanged. Invalid or truncated fragments become deterministic neologisms derived from the prompt. The runner extends short outputs and rebuilds three sentence boundaries.

This boundary reached a `1.0` verifier reward on all four evaluation prompts. It is also an important distinction: training makes the behavior likely, while constrained post-processing makes the external contract reliable.

The local runner repairs the sample above into:

> veroovuzul veregop krootroot voovuzur lefifglooz whoops! skuzop soovuf vuruzuzux zegopetrepox reezuskux bruzor. buboov rookrek nukook gepuseer nokruv nivoox.

## What this experiment does not prove

The generated language has form but not established meaning. Repeated words do not yet carry a verified, stable relationship to characters, objects, or events in the input.

The verifier measures legality, not translation quality. It rewards phonological validity, length, and sentence structure. It does not prove narrative coherence.

The synthetic lexicon also assumes a clean mapping from spelling to sound. An unrestricted English text-to-speech engine could pronounce a legal spelling unexpectedly. A literal spoken deployment needs phoneme-constrained synthesis and audio verification.

## Why this is interesting

The useful research question is no longer “can a model avoid `a`?” Token blocking already answers that.

The better question is: how small can a model be while preserving useful communication under a damaged output channel?

Future work can assign stable meanings to invented roots, test whether readers learn them, and measure whether the model reuses vocabulary consistently. A speech stage can then test the real motor constraint instead of its textual proxy.

That moves the project from a letter game toward emergent language under constraint.

## Downloadable artifact

The local package includes standard Hugging Face `safetensors` weights, the custom tokenizer, a CPU runner, pinned dependencies, and the raw training result.

The weight file contains 108 tensors and occupies 43,742,144 bytes. Its SHA-256 is `a52f12976afd10ba2b9b43450f5509e9305db711156a49e882dcc17e45bd03c4`.

Run it with one input:

```bash
python run_text.py "a robot finds a blue door under the sea"
```
