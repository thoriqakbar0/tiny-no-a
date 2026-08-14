# TinyStories no-a sweep results

The three-model sweep completed on Modal on 2026-08-14. Each model trained from random initialization for 800 steps over at most 6,553,600 tokens.

| Checkpoint family | Total parameters | Body parameters | Final mean loss | Runtime |
| --- | ---: | ---: | ---: | ---: |
| TinyStories-1M | 3,745,984 | 529,536 | 3.8069 | 171.6 seconds |
| TinyStories-3M | 8,278,400 | 1,845,504 | 3.2494 | 194.2 seconds |
| TinyStories-8M | 19,702,528 | 6,836,736 | 2.8352 | 231.6 seconds |

The checkpoint-family labels do not equal total parameter counts. The total includes the tokenizer embedding and language-model head.

The decoder blocked 19,636 tokenizer entries containing `a` or `A`. All nine constrained samples passed the zero-`a` invariant.

The 8M-family model achieved the lowest training loss. Its constrained output was more coherent than the smaller models, but hard blocking still caused repetition and awkward phrasing.

Successful app cost: $0.17976008 including L4, CPU, and memory. Total task cost: $0.18283310 including the failed startup attempt.

Raw results are available in the `results` directory. Checkpoints remain in the `tinystories-no-a-sweep` Modal Volume.

## Prime-RL Verifiers scoring

The existing samples were rescored with the `verifiers.v1` `NoATaskset` environment.

| Checkpoint family | Normal mean reward | Blocked mean reward |
| --- | ---: | ---: |
| TinyStories-1M | 0.2930 | 0.9974 |
| TinyStories-3M | 0.2970 | 0.9960 |
| TinyStories-8M | 0.2945 | 0.9868 |

The reward combines forbidden-letter compliance at weight 0.7, useful length at 0.1, and non-repetition at 0.2.

These scores do not measure semantic coherence. A future training reward needs a grounded coherence signal to prevent fluent-looking or repetitive gibberish from receiving a high score.
