# Token compression experiment

## Objective

Find the vocabulary size that places the most useful TinyStories text into each token without wasting a tiny model's parameter budget. Then spend additional compute on the winning configuration.

## Approved scope

- Modal compute cap: $1.50.
- Tokenizers: byte-level BPE with 4,000, 8,000, and 16,000 requested entries.
- Model body: the official `roneneldan/TinyStories-8M` GPT-Neo configuration.
- Sweep: 2,000 steps per tokenizer.
- Continuation: the lowest-bits-per-byte candidate continues to 10,000 total steps.
- Constraint: blocked generation must contain no `a` or `A`.
- Verifier: `verifiers.v1` from `verifiers==0.3.0`.

## Controlled variables

Every candidate uses the same model body, seed, source dataset, shuffled stream, batch size, context length, optimizer, learning-rate schedule, prompt set, and token budget.

The input and output embedding matrices are tied. This prevents the vocabulary from paying twice for equivalent weights.

Stories are packed into continuous 256-token sequences. No padding tokens consume training compute.

## Tokenizer construction

Each tokenizer trains on the same deterministic 50,000-story TinyStories sample. It uses NFKC normalization and byte-level BPE.

Compression is measured on 1,000 fixed validation stories:

- characters per token;
- tokens per word;
- actual vocabulary size;
- forbidden-token count and fraction.

## Model selection

Training losses from different tokenizers are not directly comparable. The sweep selects the lowest validation bits per byte.

Bits per byte divides total token negative log-likelihood by decoded UTF-8 bytes and `log(2)`. Lower is better.

The report also preserves total parameters, body parameters, Verifiers rewards, runtime, samples, and exact forbidden-token compliance.

## Cost guardrails

The experiment uses one L4 per training job. Three 2,000-step jobs run in parallel. Only the winner receives the 10,000-step budget.

Each function has a 75-minute timeout. Step counts provide the primary cost bound. The run must stop if observed billing approaches $1.50.

## Commands

```bash
python3 -m py_compile compression_sweep.py
uv run --with modal --with verifiers==0.3.0 --with 'pytest<9.1' python -m pytest -q
modal run --timestamps compression_sweep.py
modal billing report --for today --show-resources
```

## Known limitations

- The sweep uses one random seed.
- Two thousand steps provide a selection signal, not convergence.
- Bits per byte measures predictive compression, not human-perceived story quality.
- The current Verifiers rubric checks letter compliance, length, and repetition. It lacks semantic coherence judging.
- Token blocking guarantees the lipogram mechanically. It does not prove the model learned the rule.

## Completed run

- Date: 2026-08-14, Asia/Jakarta.
- Modal app: `tinystories-token-compression`.
- Run id: `ap-XDShyWRqbqT8sVMkrWwm7D`.
- Hardware: one Nvidia L4 per training worker.
- Compression-run cost: `$0.86731718`.
- Approved cap: `$1.50`.
- Tests: eight passed before launch.

The cost includes `$0.79600263` for L4, `$0.05252131` for CPU, and `$0.01879324` for memory.

## Tokenizer results

| Tokenizer | Characters/token | Tokens/word | Blocked tokens | Blocked vocabulary |
| --- | ---: | ---: | ---: | ---: |
| BPE 4k | 4.0012 | 1.2787 | 1,233 | 30.83% |
| BPE 8k | 4.1604 | 1.2298 | 2,739 | 34.24% |
| BPE 16k | 4.1917 | 1.2206 | 5,893 | 36.83% |

Larger vocabularies compress validation text better. They also remove more choices during no-`a` decoding.

## Sweep results

| Tokenizer | Total parameters | Body parameters | Steps | Tokens | Final loss | Bits/byte | Runtime |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BPE 4k | 7,860,736 | 6,836,736 | 2,000 | 16,384,000 | 2.3333 | 0.72168 | 390.1s |
| BPE 8k | 8,884,736 | 6,836,736 | 2,000 | 16,384,000 | 2.3646 | 0.70889 | 403.6s |
| BPE 16k | 10,932,736 | 6,836,736 | 2,000 | 16,384,000 | 2.3472 | **0.70304** | 463.2s |

The BPE 16k model won by validation bits per byte. Its embedding table increased total parameters by 39% over BPE 4k.

## Additional compute result

The final BPE 16k job trained for 10,000 steps and 81,920,000 packed tokens.

- Final mean loss: `1.787264`.
- Validation bits per byte: `0.505231`.
- Runtime: `2,071.38s`, or about 34.5 minutes.
- Mean blocked Verifiers reward: `0.934583`.
- No-`a` compliance: three of three samples passed.

Bits per byte improved 28.1% from the 2,000-step BPE 16k result.

## Checkpoint incident

The final worker reported `resumed_from_step: 0`. It retrained from initialization instead of continuing step 2,000.

The winning checkpoint existed in the Modal Volume. The new worker initially saw an older mounted snapshot.

The implementation now calls `volume.reload()` before checking result and checkpoint files. Future reruns can see committed sweep state.

This incident spent more compute than intended. The run still stayed `$0.63268282` below the approved cap.

## Output preview

Prompt:

> The little dog looked into the box.

Normal generation:

> Suddenly, the old man saw something empty he hadn't his grandson�wardr C©©

No-`a` generation:

> Suddenly, the old kid: there were two of three1O cents�Lr C©©

The blocked output contains no `a` or `A`. It is not a coherent story.

Another blocked example repeats heavily:

> Once upon upon upon: there there were two boys were E�r C©©

## Interpretation

The experiment succeeded as a compression and mechanical-constraint test. It did not produce a useful story model.

The 10,000-step result predicts validation bytes much better. Sample quality remains malformed and semantically weak.

The current verifier can be gamed. It rewards letter exclusion, useful length, and limited trigram repetition without testing coherence.

The next experiment should add semantic and fluency rewards. It should also reject replacement characters and broken byte sequences.

## Artifacts

Downloaded JSON results live in `compression-results/`. Model checkpoints remain in the `tinystories-token-compression` Modal Volume.
