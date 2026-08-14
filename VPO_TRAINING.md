# VPO training and playground

## Full run

The completed run applied 100 Vector Policy Optimization updates to the 10.9-million-parameter English positive-story checkpoint.

- Modal run: `ap-sAHhYEDw0XOCiE4nB5iHAc`
- Runtime: 88.09 seconds
- Parameter delta: `0.0526928` L2
- Training prompts: 10
- Held-out evaluation prompts: 4
- Evaluation samples per policy: 48
- Candidates per rollout set: 3

The checkpoint and result record live in the `tinystories-token-compression` Modal Volume:

- `runs/bpe-16k-english-positive-story-vpo/model.pt`
- `runs/bpe-16k-english-positive-story-vpo/result.json`

## Controlled result

Both policies received the same prompts, seeds, temperature, token limit, sample count, and Prime-RL verifier.

| Metric | SFT baseline | VPO model | Change |
| --- | ---: | ---: | ---: |
| Subject/theme pass rate | 39.58% | 70.83% | +31.25 points |
| Subject/theme best-of-three | 50% | 75% | +25 points |
| Strict no-a story pass rate | 93.75% | 87.5% | -6.25 points |
| Strict best-of-three | 100% | 100% | 0 |
| Mean verifier reward | 0.991303 | 0.980510 | -0.010793 |
| Mean VPO expected-best | 0.801970 | 0.861896 | +0.059926 |
| Unique-story rate | 97.92% | 100% | +2.08 points |

The model followed held-out subjects and themes more often. It also broke a hard story rule more often on individual samples. Best-of-three selection kept at least one strict candidate in every evaluated set.

This is the useful result: VPO improved the target behavior, but moved some probability away from the original hard contract. It is not an across-the-board improvement.

## Cost

The full run cost `$0.02289327`:

- L4: `$0.02133335`
- CPU: `$0.00125154`
- Memory: `$0.00030838`

## Public comparison endpoint

`vpo_story_api.py` loads the saved VPO checkpoint from the Volume and samples exactly three raw stories on one bounded CPU container.

```bash
modal deploy vpo_story_api.py
```

The deployed endpoint is:

`https://thoriqakbar0--tiny-vpo-stories.modal.run`

Request:

```json
{"prompt":"a bird with one book by the river"}
```

The response contains all three candidates, their eight-dimensional verifier scores, the 100-update model label, and the selected candidate index. Selection prefers:

1. the complete hard contract;
2. subject/theme coverage;
3. Prime-RL verifier reward;
4. story arc and lexical diversity.

The endpoint accepts only one prompt of at most 160 characters. It exposes no temperature, token-count, batch-size, or candidate-count controls. Modal caps it at one CPU container.

The endpoint is public because the browser playground calls it directly. The `/vpo` page is unlisted and marked `noindex,nofollow`; that is obscurity, not authentication.

## Reproduce

```bash
uv run --no-project --with pytest --with modal pytest -q \
  test_vpo_story_api_core.py \
  test_english_story_vpo_core.py \
  test_story_runtime.py

modal run english_story_vpo_train.py --steps 100
modal deploy vpo_story_api.py
```
