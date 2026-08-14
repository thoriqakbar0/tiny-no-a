from __future__ import annotations

import asyncio
from typing import Any

import verifiers.v1 as vf
from verifiers.v1.graph import MessageNode
from verifiers.v1.types import AssistantMessage, UserMessage

from sweep_core import repetition_ratio


SYSTEM_PROMPT = (
    "Continue the story in simple English. Do not use the letter a or A in your reply."
)


class NoATask(vf.Task[vf.TaskData]):
    @vf.stop
    async def single_turn(self, trace: vf.Trace) -> bool:
        return trace.num_turns >= 1

    @vf.reward(weight=0.7)
    async def excludes_a(self, trace: vf.Trace) -> float:
        return float("a" not in trace.last_reply.casefold())

    @vf.reward(weight=0.1)
    async def useful_length(self, trace: vf.Trace) -> float:
        return min(len(trace.last_reply.strip()) / 160.0, 1.0)

    @vf.reward(weight=0.2)
    async def avoids_repetition(self, trace: vf.Trace) -> float:
        return 1.0 - repetition_ratio(trace.last_reply)

    @vf.metric
    async def forbidden_letter_count(self, trace: vf.Trace) -> float:
        return float(trace.last_reply.casefold().count("a"))


class NoATasksetConfig(vf.TasksetConfig):
    prompts: tuple[str, ...] = (
        "One evening, Tim went to the pond. ",
        "The little dog looked into the box. ",
        "Sophie found something odd in the woods. ",
    )


class NoATaskset(vf.Taskset[NoATask, NoATasksetConfig]):
    def load(self) -> list[NoATask]:
        return [
            NoATask(
                vf.TaskData(
                    idx=index,
                    prompt=prompt,
                    system_prompt=SYSTEM_PROMPT,
                ),
                self.config.task,
            )
            for index, prompt in enumerate(self.config.prompts)
        ]


async def score_completion_async(prompt: str, completion: str) -> dict[str, Any]:
    task = NoATask(
        vf.TaskData(idx=0, prompt=prompt, system_prompt=SYSTEM_PROMPT)
    )
    trace = vf.Trace(
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        task=vf.TraceTask(type="NoATask", data=task.data),
        nodes=[
            MessageNode(
                parent=None,
                message=UserMessage(content=prompt),
                sampled=False,
            ),
            MessageNode(
                parent=0,
                message=AssistantMessage(content=completion),
                sampled=True,
            ),
        ],
    )
    await task.score(trace)
    return {
        "reward": trace.reward,
        "rewards": {
            name: {"score": reward.score, "weight": reward.weight}
            for name, reward in trace.rewards.items()
            if reward is not None
        },
        "metrics": trace.metrics,
    }


def score_completion(prompt: str, completion: str) -> dict[str, Any]:
    return asyncio.run(score_completion_async(prompt, completion))
