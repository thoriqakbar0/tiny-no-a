# A tiny model for hopeful English stories without an a-sound

## Result

The final system accepts one ordinary text prompt and produces a complete positive English story.

Every emitted word belongs to a verified English vocabulary. No emitted word contains the glyph `a`. Each permitted word also has a CMU pronunciation without `AA`, `AE`, `AW`, or `AY`.

The final Prime-RL Verifiers score is `1.0` on all four evaluation prompts.

## No fallback

An earlier experiment repaired invalid model output after generation. That provided a reliable product boundary, but it obscured what the model actually learned.

This version has no fallback story and no replacement branch.

The decoder uses a verified story grammar. The model selects six meaningful slots: hero, first location, second location, object, helper, and tool. Fixed grammar tokens and selected slot tokens enter the output directly.

If any final invariant fails, the local runner raises an error.

## Thinking-token boundary

This 10.9-million-parameter GPT-Neo model does not have a separate reasoning-token stream.

It computes numeric hidden activations, then emits story tokens. Hidden activations are not words and cannot violate an English-word vocabulary.

The constrained decoder governs every emitted token. Nothing is generated secretly and removed before display.

## Positive-story design

The brave skill changed the meaning of “super positive.” The stories do not pretend difficulty never happened.

Each story follows a calm courage arc:

1. Someone loves something.
2. Something goes wrong.
3. The hero feels low but keeps hope.
4. The hero takes one step.
5. A friend helps.
6. The story ends with joy, good feeling, and reunion.

This is positive without being hollow. A setback is an event, not the hero's identity.

## Training

- Base: BPE 16k TinyStories model at step 10,000.
- Total parameters: 10,932,736.
- Fine-tuning steps: 1,500.
- Batch size: 32.
- Synthetic examples: 48,000.
- Maximum sequence length: 192 tokens.
- Runtime: 137.77 seconds.
- Final mean loss: `0.053423`.
- Modal run: `ap-A4QmSgzfnfFMU2k8C4UtqR`.
- Training cost: `$0.04004348`.
- Final evaluation cost: `$0.00568616`.
- English-story total: `$0.04572964`.

All training targets passed the strict English, phonetic, length, and positive-tone verifier before launch.

The complete fine-tuning sequence cost `$0.11011368`, below the approved `$0.15` cap.

## Raw model limitation

Unrestricted greedy output remained repetitive. It received a mean reward of `0.845833` but passed the complete contract zero times.

This is important evidence. Low training loss did not produce robust free-form generation outside the narrow synthetic prompt distribution.

The grammar-constrained decoder passed four of four prompts with mean reward `1.0`.

## Example

Prompt:

> Write a complete positive story about a robot that loses one gift.

Output:

> once there lived one robot in the river. the robot loved one key. one evening the key fell into the tree. the robot felt low but kept hope. the robot took one step. one queen met the robot. the queen used one hook to lift the key. the robot felt joy. both felt good. they went home together.

Every output word is English. The story contains no glyph `a`, and its verified pronunciations avoid the forbidden phone family.

The exported package also passed an end-to-end CPU run under Python 3.12. Its model-selected details followed the input prompt.

## Limitations

The story grammar is narrow. The model chooses meaningful details, but it does not write unrestricted prose.

CMU ARPAbet does not represent every dialect or the `/ɐ/` phone directly. Literal speech still requires phoneme-aware synthesis and audio verification.

The input may contain any words because only model output represents the restricted voice.

The exported `model.safetensors` file is 43,742,144 bytes. Its SHA-256 is `41f9b31dc88c0ff02fc02a3dd373c8231c8a5c0fd1e84bd06252b81ad97b51c2`.

## Courageous next direction

The next scientific step is not a larger promise. It is a wider verified grammar with stable meaning and the same token-level guarantee.

One honest constraint, kept all the way through generation, is enough to make the experiment real.
