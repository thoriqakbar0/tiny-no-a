# English-only verification audit

## Requested contract

Given one text prompt, produce a short story using only recognized English words.

The previous world rule still applies:

- no glyph `a`;
- no `/a/`, `/ɑ/`, `/æ/`, or `/ɐ/`-family articulation;
- 8–64 words;
- at least one sentence boundary.

## Lexical boundary

A valid English word must meet every condition:

- ASCII alphabetic spelling;
- no glyph `a`;
- English `wordfreq` score of at least `2.0`;
- at least one CMU Pronouncing Dictionary pronunciation;
- no `AA`, `AE`, `AW`, or `AY` ARPAbet phone.

The phonetic check is conservative but incomplete. CMU ARPAbet does not represent `/ɐ/` directly.

## Audit of the current model

The invented-story model fails the English-only contract by design.

| Output | Words | Recognized English words | English rate |
| --- | ---: | ---: | ---: |
| Raw evaluation | 44 | 4 | 9.09% |
| Guarded evaluation | 83 | 4 | 4.82% |

The raw recognized forms were `gree`, `kru`, `mok`, and `whoops`. Only `whoops` remained in guarded output.

These frequency matches do not prove every recognized fragment is appropriate English in context.

The strict pronunciation-aware verifier is more selective:

| Output | Mean reward | Strict passes | Safe-English coverage |
| --- | ---: | ---: | --- |
| Raw evaluation | 0.155208 | 0/4 | 0%, 0%, 8.33%, 0% |
| Guarded evaluation | 0.181481 | 0/4 | 4.35%–5.26% |

Only `whoops` passes the complete English, pronunciation, and missing-`a` checks.

## Verifier

`EnglishOnlyStoryTask` is implemented with Prime-RL Verifiers v1.

It scores English vocabulary coverage, the no-`a` phonetic rule, story length, and sentence structure.

The strict contract requires every word to pass. Partial vocabulary coverage cannot produce a passing metric.

## Known-good example

> once there lived one robot in the woods. the robot loved one gift. one evening the gift fell into the river. the robot felt low but kept hope. one friend met the robot. the friend used one rope to lift the gift. the robot felt joy. both felt good. they went home together.

This example passes the English-only verifier.

The verifier now also requires at least three positive words for the final story model.

## Conclusion

The current downloadable weights are not an English-only model. A new fine-tune or constrained English decoder is required.

No new training run was launched during this audit.
