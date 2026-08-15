# Wide subject retraining

## Question

Can the 10.9M-parameter story model learn a broader `subject -> story` contract without a runtime prefix?

The widened catalog contains 24 subjects and safe output terms. Examples include `cat -> kitty`, `computer -> robot`, and `airplane -> jet`.

## Data and controls

`wide_story_data.py` builds 96 training prompts from four prompt shapes. It generates complete positive stories that repeat the requested safe subject term.

Twelve held-out prompts test wording not used as an exact training template. Each policy receives the same prompts and random seeds. Each checkpoint produces 144 raw stories: four groups of three per prompt.

The evaluation reports two contracts separately:

1. The language contract verifies English words, positive story structure, the written `a`, and the forbidden `AA`, `AE`, `AW`, and `AY` CMU phones.
2. Subject coverage requires the requested subject or its safe term at least three times. This reward is gated behind the hard language rules.

The public API selects a story only when both contracts pass.

## Runs

| Run | Updates | Examples or samples | L4 runtime |
| --- | ---: | ---: | ---: |
| SFT smoke | 20 | 640 examples | 19.93 s |
| VPO smoke | 2 | 48 sampled stories | 20.53 s |
| widened SFT | 1,000 | 32,000 examples | 97.50 s |
| widened VPO | 100 | 2,400 sampled stories | 89.10 s |

The four runs used 227.05 L4-seconds. At Modal's current `$0.000222` L4-second rate, the known GPU component is about `$0.0504`. CPU and memory add a small amount. The total remained below the approved `$0.12` ceiling.

## Result

| Policy | Language single story | Subject single story | Subject best-of-three | Language best-of-three | Mean verifier reward |
| --- | ---: | ---: | ---: | ---: | ---: |
| previous VPO | 53.47% | 7.64% | 16.67% | 79.17% | 0.888606 |
| widened SFT | 96.53% | 96.53% | 100% | 100% | 0.992397 |
| widened VPO | 96.53% | 96.53% | 100% | 100% | 0.992397 |

The widened SFT run created the useful behavior. It raised subject adherence by 88.89 percentage points over the previous VPO checkpoint.

The subsequent VPO run was effectively flat. It changed parameter L2 distance by `0.034709`, but strict pass, subject pass, best-of-three pass, mean verifier reward, and unique-story rate did not change. Expected-best reward rose only `0.000057`.

This is a negative VPO result, not a VPO win. The reward was already saturated on most rollout sets, so many steps had zero normalized advantage.

## Raw example

Prompt:

```text
cat
```

Widened model output:

```text
once there lived one kitty in the zoo. the kitty loved one toy. one evening the piece fell into the river. the kitty felt low but kept hope. the kitty took one step. one robot met the kitty. the robot used one spoon to lift the toy. the kitty felt joy. both felt good. they went home together.
```

The model produced `kitty` itself. The evaluation and current API do not prewrite a subject prefix.

## Reproduce

The default commands are cheap smoke runs:

```bash
modal run wide_story_train.py
modal run english_story_vpo_train.py --profile wide
```

The full commands spend L4 time:

```bash
modal run wide_story_train.py --full
modal run english_story_vpo_train.py --profile wide --steps 100
```

Artifacts live in the `tinystories-token-compression` Modal Volume:

```text
runs/bpe-16k-wide-subject-sft/
runs/bpe-16k-wide-subject-vpo/
```

`wide-vpo-story-model/` contains portable `safetensors` weights and a local text runner.

## Live comparison

The Modal service loads the widened SFT and VPO checkpoints in one CPU container. For each request, both models receive the same prompt and sampling seed. Each model produces three raw stories, and each result passes through the same verifier and selection policy.

The response keeps the VPO result at the original top-level fields. Its `sft_baseline` field contains the matched SFT result. This preserves the earlier response contract while adding the controlled comparison.
