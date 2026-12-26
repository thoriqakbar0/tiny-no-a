# TinyStories no-a experiments

Can a tiny language model tell a story without the letter `a`? This repo has the training code, saved results, and three small models from that experiment. Each model has 10.9 million parameters and runs on a CPU.

Yes, if the decoder blocks the letter. That guarantee says nothing about whether the story makes sense. The later runs train on synthetic stories, and the most reliable runner fills blanks in a fixed story template:

> once there lived one robot in the river. the robot loved one key. one evening the key fell into the tree. the robot felt low but kept hope. the robot took one step. one queen met the robot. the queen used one hook to lift the key. the robot felt joy. both felt good. they went home together.

That story is from the [saved evaluation](english-positive-story-model/evaluation.json), for the prompt "Write a complete positive story about a robot that loses one gift." The model chose the key itself. The current runner uses supported words from your prompt, so the same request now gets a gift.

## Run a saved model

You need Git and Python 3.11 or 3.12. The model weights come with the clone. You don't need a GPU or a Modal account.

```bash
git clone https://github.com/thoriqakbar0/tiny-no-a.git
cd tiny-no-a/english-positive-story-model
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run_text.py "a robot loses one gift in the woods"
```

If you use Python 3.11, replace `python3.12` with `python3.11`. The install downloads PyTorch.

The command prints one story about a robot, a gift, and the woods. It stops with an error if the story breaks the runner's word rules.

The other two models use the same steps from their own folders. Their commands and supported prompts are in each README.

| Folder | What it writes | How the runner treats the output |
| --- | --- | --- |
| [`english-positive-story-model`](english-positive-story-model/README.md) | Positive English stories | Fills six slots in a fixed template |
| [`wide-vpo-story-model`](wide-vpo-story-model/README.md) | English stories about 24 subjects | Samples three raw stories and prints the highest-ranked one |
| [`whoops-story-model`](whoops-story-model/README.md) | Stories made of `whoops` and invented words | Replaces invalid words and extends short stories |

## What the letter check shows

A story can avoid `a` for different reasons. Check which one applies before you credit the model.

- **Constrained decoding.** The first sweep and the token compression run block every token that contains `a` or `A`. The positive story runner goes further. It writes a fixed template, and fills each slot with a supported word from your prompt or the model's choice from a word list. The decoder makes the output pass. A pass does not show that the model learned the rule.
- **Trained behavior.** Raw samples with no blocking or repair show what training changed. The widened model passed the full language check on 139 of 144 raw stories. All four raw samples from the positive story model avoided `a`, but they got stuck repeating words and none passed the full check.
- **Reranking.** The wide runner samples three raw stories and prints the best one. "Best of three" counts a group as a pass when at least one story passes. Reranking picks from what the model wrote. If all three stories break a rule, it still prints one of them. Its ranking looks at the letter, subject, length, positive words, and ending. It does not check vocabulary or sounds. The 139 of 144 result comes from the full evaluation check, not this runner.

The invented-word runner uses a fourth method, repair after generation. Pass `--show-raw` to compare the model's own output with the repaired story.

The checks also cover different things. The first sweep checks only for the letter. The English checks also require known words and reject the `AA`, `AE`, `AW`, and `AY` sounds listed in the CMU Pronouncing Dictionary. No check listens to audio or measures whether a story is coherent.

## Results

All runs are from August 2026. Each used one training seed.

### First sweep

The sweep trained the official TinyStories 1M, 3M, and 8M architectures from random initialization for 800 steps. The models shared a data stream, tokenizer, seed, batch size, sequence length, and step budget.

| Architecture | Total parameters | Final mean loss | Blocked samples without `a` |
| --- | ---: | ---: | ---: |
| 1M | 3,745,984 | 3.8069 | 3 of 3 |
| 3M | 8,278,400 | 3.2494 | 3 of 3 |
| 8M | 19,702,528 | 2.8352 | 3 of 3 |

The architecture names describe the transformer body, not the total parameter count. The 8M architecture had the lowest loss, but blocking still caused repetition and awkward phrasing. The successful run cost $0.17976, or $0.18283 with one failed startup.

Read the normal and blocked samples side by side in [`results/`](results), or read the [sweep report](RESULTS.md).

### Follow-up runs

| Run | What happened | Report |
| --- | --- | --- |
| Token compression | A 16k vocabulary beat 4k and 8k. After 10,000 steps it reached 0.505231 validation bits per byte. All three blocked samples avoided `a`, and the stories were incoherent. | [Compression](COMPRESSION_EXPERIMENT.md) |
| Whoops or an invented word | All four raw replies were invented words without `a`. Two prompts called for `whoops`, and the model missed both. | [Whoops](WHOOPS_NEOLOGISM.md) |
| Invented stories | All four raw stories avoided `a`, and about 91% of their words passed the invented-word check. None passed the whole story check without repair. | [Invented stories](INVENTED_STORY_MODEL.md) |
| English-only audit | Only 9.09% of the raw words from the invented-story model matched the English word list. That led to the English models. | [Audit](ENGLISH_ONLY_AUDIT.md) |
| Positive English stories | The template decoder passed four of four prompts. All four raw outputs avoided `a`, but none passed the full check. | [Positive stories](ENGLISH_POSITIVE_STORY.md) |
| VPO smoke test | Two updates changed the weights. The test showed that the training path works, not that the model improved. | [Smoke test](VPO_SMOKE.md) |
| First full VPO run | Subject and theme coverage rose from 39.58% to 70.83%. Strict passes on single stories fell from 93.75% to 87.5%. | [VPO training](VPO_TRAINING.md) |
| Wider subjects | Supervised training on 24 subjects raised subject coverage from 7.64% to 96.53%. Another 100 VPO updates left that rate unchanged. | [Wide retraining](WIDE_RETRAINING.md) |
| VPO v2 | The best of 12 stories scored higher, from 0.730142 to 0.740155. Strict passes fell from 57.64% to 55.56% on single stories, and from 100% to 97.92% on the best of three. No story included all three requested details. | [VPO v2](VPO_V2.md) |

VPO is [Vector Policy Optimization](https://arxiv.org/abs/2605.22817). It trains on several reward scores for each group of stories. These runs use a small adaptation of the method. The evaluation prompts and checks differ between runs, so compare numbers only within a row.

### Limits

- The samples are small. The first sweep checked nine blocked outputs, and several follow-ups used four prompts.
- The English stories follow a narrow pattern learned from synthetic examples. They are not evidence of open-ended writing.
- The letter check looks for plain `a` and `A`. It does not catch accented letters. One blocked 1M sample ends with a stray `â`.
- The first sweep's reward gives 70% of its weight to avoiding `a`. The rest covers length and repetition, so an incoherent story can score well.
- The JSON results for the first full VPO run and VPO v2 are not in this repo. Their numbers come from the reports.

## Check the saved results

These commands run on your machine. They don't start a Modal job. Run them from the repository root with [uv](https://docs.astral.sh/uv/) installed.

Run the tests:

```bash
uv run --no-project --python 3.12 \
  --with pytest \
  --with 'verifiers[modal]==0.3.0' \
  --with wordfreq==3.1.1 \
  --with cmudict==1.1.3 \
  python -m pytest -q
```

Rescore the first sweep's saved samples:

```bash
uv run --no-project --python 3.12 --with verifiers==0.3.0 python rescore_results.py
```

The second command rewrites `results/verifier-summary.json`. Run `git diff results/` afterward. No output means your scores match the saved ones.

The scorer is `NoATaskset` in [`no_a_verifier.py`](no_a_verifier.py). It uses `verifiers.v1`, so you can reuse it in Prime-RL.

## Train the first sweep again

Training runs on [Modal](https://modal.com) and charges your account. You need a Modal account with access to L4 GPUs.

```bash
python3 -m pip install modal
modal setup
modal run --detach sweep.py
```

The run starts three L4 containers in parallel. Each attempt can last 90 minutes, and Modal can retry each container once. At the rate used for this project, $0.000222 per L4 second, the GPU ceiling is about $3.60 without retries and $7.20 with them. CPU and memory cost extra. The recorded run cost about $0.18.

Check the logs and the bill:

```bash
modal app logs tinystories-no-a-sweep
modal billing report --for today --show-resources
```

The results and checkpoints go to the `tinystories-no-a-sweep` Modal Volume. If a model's result is already there, `sweep.py` returns it and does not train again.

### Train the follow-ups

The follow-ups load checkpoints from the `tinystories-token-compression` Volume in your Modal account. A new account must run them in this order. Read the linked report for costs before you start each one.

1. `modal run compression_sweep.py` trains the base model. The [recorded run](COMPRESSION_EXPERIMENT.md) cost $0.87.
2. `modal run english_story_train.py` trains the [positive story model](ENGLISH_POSITIVE_STORY.md).
3. `modal run english_story_vpo_train.py --steps 100` runs the [first full VPO training](VPO_TRAINING.md).
4. `modal run wide_story_train.py --full` trains the [wider subjects](WIDE_RETRAINING.md) from the step 3 checkpoint.
5. `modal run english_story_vpo_train.py --profile v2 --steps 100` runs [VPO v2](VPO_V2.md) from the step 4 checkpoint. Use `--profile wide` instead to repeat the VPO run in the wider-subject report.

`whoops_neologism_train.py` trains the invented-story model and needs only step 1. You can't repeat the recorded run exactly. That run started from the single-word model, and no script here trains it now. In a new account, the script starts from the step 1 model instead.

## Hosted demo

The [story playground](https://ta-0.com/vpo) compares the widened supervised model with VPO v2 on the same prompt and seed. Enter one subject, one object, and one place, such as `cat, puzzle, moon`. Modal receives your prompt, so leave out private information.

[`vpo_story_api.py`](vpo_story_api.py) runs the playground's model service. [`story_api.py`](story_api.py) is a separate, authenticated service for the positive story model. See [the API guide](STORY_API.md) to deploy it to your own account.
