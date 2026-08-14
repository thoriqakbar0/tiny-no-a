# VPO smoke test

## Result

The smoke test proved that the 10.9-million-parameter story model can receive a Vector Policy Optimization update on one Nvidia L4.

The final two-step run produced nonzero VPO advantages, nonzero gradients, and a model-parameter delta of `0.00401412` in L2 norm.

This is a pipeline result, not evidence that VPO improves the model. The matched evaluation contained only 24 samples.

## Controlled comparison

Both models received the same two prompts, random seeds, sample count, temperature, token limit, and Prime-RL verifier.

| Metric | SFT baseline | VPO smoke | VPO minus baseline |
| --- | ---: | ---: | ---: |
| Strict passes | 23/24 | 24/24 | +1 pass |
| Strict pass rate | 95.83% | 100% | +4.17 points |
| Best-of-three contract sets | 8/8 | 8/8 | 0 |
| Mean verifier reward | 0.995833 | 1.000000 | +0.004167 |
| Mean VPO expected-best | 0.939103 | 0.938853 | -0.000250 |
| Unique-story rate | 95.83% | 95.83% | 0 |

The strict score improved by one sample, while the VPO target moved slightly down. With this sample size, neither movement establishes an improvement.

## Method

The run started from `/compression/runs/bpe-16k-english-positive-story/model.pt`, the completed 1,500-step SFT checkpoint.

Each prompt group contained eight rollouts. Each rollout set contained three independently sampled stories. The implementation used the own-pool objective from [Vector Policy Optimization](https://arxiv.org/abs/2605.22817):

`E_w[max_s w dot r_s]`, with 100 shared `Dirichlet(alpha=1)` scalarizations.

The set advantage was population-normalized across the eight rollouts. The optimizer used dual-clip PPO, a `0.2` clip, a `3.0` lower dual clip, and a `0.001` K3 reference-KL coefficient.

This lightweight adaptation samples the three set members independently. It does not reproduce the paper's single autoregressive multi-answer chain or the complete veRL training stack.

## Reward vector

The first smoke attempt used only the five existing Prime-RL rewards:

- English vocabulary
- forbidden glyph and sound exclusion
- story length
- sentence structure
- positive tone

Every three-story set contained one perfect candidate. All own-pool rewards became `1.0`, every normalized advantage became zero, and the model received no gradient.

The corrected smoke retained those five rewards and added three continuous dimensions:

- prompt coverage
- complete story arc
- lexical diversity

Soft story rewards remain gated behind perfect English-vocabulary and forbidden-sound compliance.

## Training evidence

Step 1 produced VPO group standard deviation `0.0300561`, gradient norm `1.98348`, and policy loss `-0.000972318`.

Step 2 produced VPO group standard deviation `0.000806843`, gradient norm `0.498334`, and K3 KL `0.0000414191`.

The final smoke checkpoint and JSON result are stored in the `tinystories-token-compression` Volume:

- `runs/bpe-16k-english-positive-story-vpo-smoke/model.pt`
- `runs/bpe-16k-english-positive-story-vpo-smoke/result.json`

## Output preview

Prompt:

> Write a complete positive story about a robot that loses one gift.

Matched SFT output:

> once there lived one robot in the hill. the robot loved one rope. one evening the rope fell into the river. the robot felt low but kept hope. the robot took one step. one robot met the robot. the robot used one hook to lift the rope. the robot felt joy. both felt good. they went home together.

Matched VPO output:

> once there lived one robot in the hill. the robot loved one rope. one evening the rope fell into the river. the robot felt low but kept hope. the robot took one step. one robot met the robot. the robot used one hook to lift the rope. the robot felt joy. both felt good. they went home together.

The examples remained identical after two tiny updates. That is expected at this scale and is another reason not to call the smoke result an improvement.

## Runtime and billing

The successful corrected run was `ap-8FgBR1Jl1lNUatR7cEEPew`.

- Runtime: 25.01 seconds
- L4: `$0.00888880`
- CPU: `$0.00032274`
- Memory: `$0.00008408`
- Successful run total: `$0.00929562`

One remote attempt exposed an inference-tensor backward error. One successful diagnostic run exposed reward saturation. Including those attempts, the total smoke-test bill was `$0.02206309`.

## Reproduce

```bash
uv run --no-project --with pytest pytest -q test_english_story_vpo_core.py
modal run english_story_vpo_train.py --steps 2
```

## Follow-up

The separately approved 100-update run is now complete. See `VPO_TRAINING.md` for its held-out comparison, checkpoint, runtime, billing, and public three-candidate playground.
