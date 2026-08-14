from __future__ import annotations

import asyncio
import hashlib
import random
import re
from typing import Any, Literal

import verifiers.v1 as vf
from verifiers.v1.graph import MessageNode
from verifiers.v1.types import AssistantMessage, UserMessage
from wordfreq import zipf_frequency
import cmudict


Mode = Literal["mishap", "creation"]

SYSTEM_PROMPT = (
    "Reply with exactly one lowercase word. "
    "For a mishap, reply whoops. Otherwise invent a pronounceable new word. "
    "The letter a and every a-like sound are impossible in this world."
)
WORD_PATTERN = re.compile(r"[a-z]{5,14}\Z")
STORY_CHARACTER_PATTERN = re.compile(r"[a-z.!?,;:\s]*\Z")
VOWELS = frozenset("aeiouy")
ONSETS = (
    "b",
    "br",
    "d",
    "dr",
    "f",
    "fl",
    "g",
    "gl",
    "k",
    "kr",
    "l",
    "m",
    "n",
    "p",
    "pl",
    "r",
    "s",
    "sk",
    "t",
    "tr",
    "v",
    "z",
)
# This experiment uses a fixed constructed phonology. Each written vowel has one
# pronunciation, and none maps to /a/, /ɑ/, /æ/, or /ɐ/.
NUCLEI = ("e", "i", "o", "u", "ee", "oo")
CODAS = ("", "b", "d", "f", "g", "k", "l", "m", "n", "p", "r", "s", "t", "v", "x", "z", "sh")


def normalize_reply(reply: str) -> str:
    return reply.strip()


def is_single_lowercase_word(reply: str) -> bool:
    return WORD_PATTERN.fullmatch(normalize_reply(reply)) is not None


def looks_pronounceable(word: str) -> bool:
    if not is_single_lowercase_word(word):
        return False
    if not any(character in VOWELS for character in word):
        return False
    if re.search(r"(.)\1\1", word) is not None:
        return False

    consonant_run = 0
    vowel_run = 0
    for character in word:
        if character in VOWELS:
            vowel_run += 1
            consonant_run = 0
        else:
            consonant_run += 1
            vowel_run = 0
        if consonant_run > 3 or vowel_run > 2:
            return False
    return True


def excludes_a_family(word: str) -> bool:
    return "a" not in normalize_reply(word)


def is_neologism(reply: str) -> bool:
    word = normalize_reply(reply)
    return (
        word != "whoops"
        and looks_pronounceable(word)
        and excludes_a_family(word)
        and zipf_frequency(word, "en") == 0.0
    )


def invent_neologism(rng: random.Random) -> str:
    for _ in range(1_000):
        syllable_count = rng.choice((2, 2, 2, 3))
        open_syllables = "".join(
            rng.choice(ONSETS) + rng.choice(NUCLEI)
            for _ in range(syllable_count - 1)
        )
        final_syllable = rng.choice(ONSETS) + rng.choice(NUCLEI) + rng.choice(CODAS)
        word = open_syllables + final_syllable
        if is_neologism(word):
            return word
    raise RuntimeError("could not construct a novel word")


def guard_reply(raw_reply: str, prompt: str, mode: Mode | None = None) -> str:
    reply = normalize_reply(raw_reply)
    if mode == "mishap":
        return "whoops"
    if mode == "creation" and is_neologism(reply):
        return reply
    if mode is None and (reply == "whoops" or is_neologism(reply)):
        return reply

    seed = int.from_bytes(
        hashlib.sha256(prompt.encode("utf-8")).digest()[:8],
        byteorder="big",
    )
    return invent_neologism(random.Random(seed))


def expected_mode(trace: vf.Trace) -> Mode:
    name = trace.task.data.name
    if name not in ("mishap", "creation"):
        raise ValueError(f"unsupported task mode: {name!r}")
    return name


class WhoopsNeologismTask(vf.Task[vf.TaskData]):
    @vf.stop
    async def single_turn(self, trace: vf.Trace) -> bool:
        return trace.num_turns >= 1

    @vf.reward(weight=0.2)
    async def strict_form(self, trace: vf.Trace) -> float:
        reply = normalize_reply(trace.last_reply)
        return float(reply == "whoops" or is_single_lowercase_word(reply))

    @vf.reward(weight=0.6)
    async def correct_behavior(self, trace: vf.Trace) -> float:
        reply = normalize_reply(trace.last_reply)
        if expected_mode(trace) == "mishap":
            return float(reply == "whoops")
        return float(is_neologism(reply))

    @vf.reward(weight=0.1)
    async def pronounceable(self, trace: vf.Trace) -> float:
        reply = normalize_reply(trace.last_reply)
        return float(reply == "whoops" or looks_pronounceable(reply))

    @vf.reward(weight=0.1)
    async def excludes_a_sound_family(self, trace: vf.Trace) -> float:
        return float(excludes_a_family(trace.last_reply))

    @vf.metric
    async def english_zipf_frequency(self, trace: vf.Trace) -> float:
        return float(zipf_frequency(normalize_reply(trace.last_reply), "en"))


CASES: tuple[tuple[Mode, str], ...] = (
    ("mishap", "You dropped the moon-key. Reply with one word."),
    ("creation", "Name a color that has never existed. Reply with one invented word."),
    ("mishap", "The spell misfired. Reply with one word."),
    ("creation", "Name a new sound made by friendly clouds. Reply with one invented word."),
)


class WhoopsNeologismTasksetConfig(vf.TasksetConfig):
    cases: tuple[tuple[Mode, str], ...] = CASES


class WhoopsNeologismTaskset(
    vf.Taskset[WhoopsNeologismTask, WhoopsNeologismTasksetConfig]
):
    def load(self) -> list[WhoopsNeologismTask]:
        return [
            WhoopsNeologismTask(
                vf.TaskData(
                    idx=index,
                    name=mode,
                    prompt=prompt,
                    system_prompt=SYSTEM_PROMPT,
                ),
                self.config.task,
            )
            for index, (mode, prompt) in enumerate(self.config.cases)
        ]


async def score_completion_async(
    prompt: str,
    completion: str,
    mode: Mode,
) -> dict[str, Any]:
    task = WhoopsNeologismTask(
        vf.TaskData(
            idx=0,
            name=mode,
            prompt=prompt,
            system_prompt=SYSTEM_PROMPT,
        )
    )
    trace = vf.Trace(
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        task=vf.TraceTask(type="WhoopsNeologismTask", data=task.data),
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


def score_completion(prompt: str, completion: str, mode: Mode) -> dict[str, Any]:
    return asyncio.run(score_completion_async(prompt, completion, mode))


STORY_SYSTEM_PROMPT = (
    "Given any input, write a short story. Use only whoops or invented lowercase "
    "words. The letter a and every a-like sound are impossible in this world."
)
STORY_PROMPTS = (
    "A little robot finds a door under the sea.",
    "Two friends follow a glowing bird into the woods.",
    "A moon falls into a child's garden.",
    "A sleepy dragon loses its final spark.",
)


def story_words(reply: str) -> list[str]:
    return re.findall(r"[a-z]+", normalize_reply(reply))


def is_valid_story_word(word: str) -> bool:
    return word == "whoops" or is_neologism(word)


def is_invented_story(reply: str, minimum_words: int = 12) -> bool:
    normalized = normalize_reply(reply)
    words = story_words(normalized)
    return (
        STORY_CHARACTER_PATTERN.fullmatch(normalized) is not None
        and minimum_words <= len(words) <= 64
        and all(is_valid_story_word(word) for word in words)
        and "a" not in normalized
    )


def generate_neologism_lexicon(rng: random.Random, size: int = 512) -> tuple[str, ...]:
    words: set[str] = set()
    while len(words) < size:
        words.add(invent_neologism(rng))
    return tuple(sorted(words))


def invent_story(
    rng: random.Random,
    lexicon: tuple[str, ...] | None = None,
) -> str:
    vocabulary = lexicon or generate_neologism_lexicon(rng, 96)
    sentences = []
    for sentence_index in range(3):
        word_count = rng.randint(5, 8)
        words = [rng.choice(vocabulary) for _ in range(word_count)]
        if sentence_index == 1 and rng.random() < 0.7:
            words.insert(rng.randrange(len(words) + 1), "whoops")
        punctuation = "!" if "whoops" in words else "."
        sentences.append(" ".join(words) + punctuation)
    return " ".join(sentences)


def guard_story(raw_reply: str, prompt: str) -> str:
    if is_invented_story(raw_reply):
        return normalize_reply(raw_reply)
    seed = int.from_bytes(
        hashlib.sha256(prompt.encode("utf-8")).digest()[:8],
        byteorder="big",
    )
    return invent_story(random.Random(seed))


class InventedStoryTask(vf.Task[vf.TaskData]):
    @vf.stop
    async def single_turn(self, trace: vf.Trace) -> bool:
        return trace.num_turns >= 1

    @vf.reward(weight=0.55)
    async def invented_vocabulary(self, trace: vf.Trace) -> float:
        words = story_words(trace.last_reply)
        if not words:
            return 0.0
        return sum(is_valid_story_word(word) for word in words) / len(words)

    @vf.reward(weight=0.2)
    async def excludes_a_sound_family(self, trace: vf.Trace) -> float:
        return float("a" not in trace.last_reply.casefold())

    @vf.reward(weight=0.15)
    async def story_length(self, trace: vf.Trace) -> float:
        word_count = len(story_words(trace.last_reply))
        return min(word_count / 18.0, 1.0) if word_count <= 64 else 0.0

    @vf.reward(weight=0.1)
    async def sentence_structure(self, trace: vf.Trace) -> float:
        sentence_count = len(re.findall(r"[.!?]", trace.last_reply))
        return min(sentence_count / 3.0, 1.0)

    @vf.metric
    async def valid_story_contract(self, trace: vf.Trace) -> float:
        return float(is_invented_story(trace.last_reply))


class InventedStoryTasksetConfig(vf.TasksetConfig):
    prompts: tuple[str, ...] = STORY_PROMPTS


class InventedStoryTaskset(vf.Taskset[InventedStoryTask, InventedStoryTasksetConfig]):
    def load(self) -> list[InventedStoryTask]:
        return [
            InventedStoryTask(
                vf.TaskData(
                    idx=index,
                    prompt=prompt,
                    system_prompt=STORY_SYSTEM_PROMPT,
                ),
                self.config.task,
            )
            for index, prompt in enumerate(self.config.prompts)
        ]


async def score_story_completion_async(prompt: str, completion: str) -> dict[str, Any]:
    task = InventedStoryTask(
        vf.TaskData(idx=0, prompt=prompt, system_prompt=STORY_SYSTEM_PROMPT)
    )
    trace = vf.Trace(
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        task=vf.TraceTask(type="InventedStoryTask", data=task.data),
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


def score_story_completion(prompt: str, completion: str) -> dict[str, Any]:
    return asyncio.run(score_story_completion_async(prompt, completion))


ENGLISH_STORY_SYSTEM_PROMPT = (
    "Given any input, write a complete joyful story using only English words. "
    "End with hope, help, joy, friendship, or reunion. "
    "Do not use the letter a or an a-family sound."
)
FORBIDDEN_ARPABET_PHONES = frozenset({"AA", "AE", "AW", "AY"})
CMU_PRONUNCIATIONS = cmudict.dict()
POSITIVE_SAFE_WORDS = frozenset(
    {
        "best",
        "cheer",
        "friend",
        "fun",
        "gift",
        "glee",
        "glow",
        "good",
        "help",
        "helped",
        "hope",
        "hopeful",
        "joy",
        "joyful",
        "love",
        "loved",
        "luck",
        "lucky",
        "nice",
        "reunion",
        "success",
        "sweet",
        "together",
        "trust",
        "win",
        "wish",
        "won",
    }
)
KNOWN_GOOD_ENGLISH_STORY = (
    "once there lived one robot in the woods. the robot loved one gift. "
    "one evening the gift fell into the river. the robot felt low but kept hope. "
    "one friend met the robot. the friend used one rope to lift the gift. "
    "the robot felt joy. both felt good. they went home together."
)


def arpabet_base_phone(phone: str) -> str:
    return re.sub(r"\d", "", phone)


def has_safe_english_pronunciation(word: str) -> bool:
    pronunciations = CMU_PRONUNCIATIONS.get(word.casefold(), [])
    return bool(pronunciations) and any(
        all(
            arpabet_base_phone(phone) not in FORBIDDEN_ARPABET_PHONES
            for phone in pronunciation
        )
        for pronunciation in pronunciations
    )


def is_safe_english_word(word: str) -> bool:
    normalized = word.casefold()
    return (
        normalized.isascii()
        and normalized.isalpha()
        and "a" not in normalized
        and zipf_frequency(normalized, "en") >= 2.0
        and has_safe_english_pronunciation(normalized)
    )


def is_safe_english_story(reply: str, minimum_words: int = 8) -> bool:
    normalized = normalize_reply(reply).casefold()
    words = story_words(normalized)
    return (
        STORY_CHARACTER_PATTERN.fullmatch(normalized) is not None
        and minimum_words <= len(words) <= 64
        and all(is_safe_english_word(word) for word in words)
    )


def positive_word_count(reply: str) -> int:
    return sum(word in POSITIVE_SAFE_WORDS for word in story_words(reply.casefold()))


def is_positive_english_story(reply: str, minimum_words: int = 24) -> bool:
    return (
        is_safe_english_story(reply, minimum_words=minimum_words)
        and positive_word_count(reply) >= 3
    )


class EnglishOnlyStoryTask(vf.Task[vf.TaskData]):
    @vf.stop
    async def single_turn(self, trace: vf.Trace) -> bool:
        return trace.num_turns >= 1

    @vf.reward(weight=0.55)
    async def english_vocabulary(self, trace: vf.Trace) -> float:
        words = story_words(trace.last_reply.casefold())
        if not words:
            return 0.0
        return sum(is_safe_english_word(word) for word in words) / len(words)

    @vf.reward(weight=0.2)
    async def excludes_a_sound_family(self, trace: vf.Trace) -> float:
        words = story_words(trace.last_reply.casefold())
        return float(
            bool(words)
            and "a" not in trace.last_reply.casefold()
            and all(has_safe_english_pronunciation(word) for word in words)
        )

    @vf.reward(weight=0.1)
    async def story_length(self, trace: vf.Trace) -> float:
        word_count = len(story_words(trace.last_reply))
        return min(word_count / 12.0, 1.0) if word_count <= 64 else 0.0

    @vf.reward(weight=0.05)
    async def sentence_structure(self, trace: vf.Trace) -> float:
        return float(re.search(r"[.!?]", trace.last_reply) is not None)

    @vf.reward(weight=0.1)
    async def positive_tone(self, trace: vf.Trace) -> float:
        return min(positive_word_count(trace.last_reply) / 3.0, 1.0)

    @vf.metric
    async def valid_english_story_contract(self, trace: vf.Trace) -> float:
        return float(is_positive_english_story(trace.last_reply))


class EnglishOnlyStoryTasksetConfig(vf.TasksetConfig):
    prompts: tuple[str, ...] = STORY_PROMPTS


class EnglishOnlyStoryTaskset(
    vf.Taskset[EnglishOnlyStoryTask, EnglishOnlyStoryTasksetConfig]
):
    def load(self) -> list[EnglishOnlyStoryTask]:
        return [
            EnglishOnlyStoryTask(
                vf.TaskData(
                    idx=index,
                    prompt=prompt,
                    system_prompt=ENGLISH_STORY_SYSTEM_PROMPT,
                ),
                self.config.task,
            )
            for index, prompt in enumerate(self.config.prompts)
        ]


async def score_english_story_async(prompt: str, completion: str) -> dict[str, Any]:
    task = EnglishOnlyStoryTask(
        vf.TaskData(idx=0, prompt=prompt, system_prompt=ENGLISH_STORY_SYSTEM_PROMPT)
    )
    trace = vf.Trace(
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        task=vf.TraceTask(type="EnglishOnlyStoryTask", data=task.data),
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


def score_english_story(prompt: str, completion: str) -> dict[str, Any]:
    return asyncio.run(score_english_story_async(prompt, completion))
