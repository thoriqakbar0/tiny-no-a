# VPO v2: compositional story training

## Why v2 exists

The widened SFT checkpoint already passed 96.53% of the old single-subject evaluation. Its later VPO run had little reward disagreement and did not improve the main metrics.

VPO v2 changes the experiment before spending on another full run:

1. Each prompt asks for one subject, one item, and one place.
2. Each detail receives its own reward component.
3. One rollout contains three stories in one autoregressive chain.
4. Later stories can see the earlier stories and try a different trade-off.
5. Evaluation reports reward-space diversity and uniform-reward best@1, best@3, best@6, and best@12.

The multi-answer chain follows the set-level setup in [Vector Policy Optimization](https://arxiv.org/abs/2605.22817). The old `legacy` and `wide` profiles remain available for reproduction.

## Prompt split

`compositional_vpo_data.py` defines 24 training prompts and 12 held-out evaluation prompts. Every prompt has exactly three verifier-recognized details.

Example training prompt:

```text
write one joyful story about airplane, one brush, and the kitchen
```

Example held-out prompt:

```text
tell a hopeful story with cat, one puzzle, and the moon
```

The v2 reward vector has eight independent dimensions:

```text
english vocabulary
forbidden sound exclusion
prompt theme 1
prompt theme 2
prompt theme 3
complete story arc
positive tone
lexical diversity
```

The detail and story-quality scores are not gated behind one another. VPO needs visible trade-offs between candidates. The final story selector can still require the hard language contract.

## Two-update smoke

- Modal run: `ap-IRRKjBSpcJImYJBluZMNHg`
- L4 function runtime: 39.50 seconds
- Updates: 2
- Sampled stories: 48
- Source: 1,000-update widened SFT checkpoint
- Output: `runs/bpe-16k-compositional-vpo-smoke/`
- Total recorded cost: `$0.01049432`
  - L4: `$0.00977783`
  - CPU: `$0.00060769`
  - Memory: `$0.00010880`

The smoke gate passed:

| Signal | Result |
| --- | ---: |
| Updates with nonzero advantage | 2 / 2 |
| Updates with nonzero gradient | 2 / 2 |
| Mean rollout-group reward standard deviation | 0.055973 |
| Parameter delta L2 | 0.004602 |
| Baseline reward-space diversity L1 | 1.659718 |

This fixes the old saturation problem at the training boundary. It does not yet prove that VPO improves the model.

## Matched smoke evaluation

The SFT baseline and two-update checkpoint received the same four held-out prompts and sampling seeds.

| Metric | SFT baseline | Two-update VPO | Change |
| --- | ---: | ---: | ---: |
| Strict single-story pass | 60.42% | 58.33% | -2.08 points |
| Strict best-of-three | 100% | 100% | 0 |
| All three prompt details | 0% | 0% | 0 |
| Reward-space diversity L1 | 1.659718 | 1.781719 | +0.122000 |
| Uniform best@1 | 0.698276 | 0.698276 | 0 |
| Uniform best@12 | 0.699451 | 0.699451 | 0 |

The model has real headroom: the baseline never completed all three requested details. Two updates increased reward-space diversity but did not improve best@12. This is suitable smoke evidence, not a result claim.

## Verification

Focused pure and Prime-RL-backed tests:

```bash
uv run --python 3.12 --no-project \
  --with pytest \
  --with 'verifiers[modal]==0.3.0' \
  --with wordfreq==3.1.1 \
  --with cmudict==1.1.3 \
  pytest -q \
  test_english_story_vpo_core.py \
  test_english_story_vpo_train.py \
  test_compositional_vpo_data.py \
  test_wide_story_data.py \
  test_whoops_neologism_verifier.py
```

Result: `33 passed`.

Run the bounded smoke again:

```bash
modal run english_story_vpo_train.py --profile v2 --steps 2
```

The full 100-update command is intentionally separate:

```bash
modal run english_story_vpo_train.py --profile v2 --steps 100
```

Do not describe the full run as successful until its held-out best@k, detail coverage, language compliance, and diversity results exist.
