from __future__ import annotations

from typing import Any

from english_story_data import HEROES, ITEMS, PLACES, TOOLS


END_OF_WORD = -1


def build_token_trie(sequences: list[list[int]]) -> dict[int, Any]:
    root: dict[int, Any] = {}
    for sequence in sequences:
        if not sequence:
            raise ValueError("word token sequence cannot be empty")
        node = root
        for token_id in sequence:
            node = node.setdefault(token_id, {})
        node[END_OF_WORD] = {}
    return root


def choose_trie_word(
    model: Any,
    input_ids: Any,
    token_trie: dict[int, Any],
    torch: Any,
) -> tuple[Any, list[int]]:
    node = token_trie
    chosen: list[int] = []
    while True:
        allowed = [token_id for token_id in node if token_id != END_OF_WORD]
        if not allowed:
            if END_OF_WORD in node:
                return input_ids, chosen
            raise RuntimeError("token trie reached an invalid state")

        with torch.inference_mode():
            logits = model(input_ids=input_ids).logits[0, -1]
        allowed_tensor = torch.tensor(allowed, device=logits.device)
        chosen_index = int(torch.argmax(logits[allowed_tensor]).item())
        token_id = allowed[chosen_index]
        chosen.append(token_id)
        next_token = torch.tensor([[token_id]], device=input_ids.device)
        input_ids = torch.cat((input_ids, next_token), dim=1)
        node = node[token_id]
        if END_OF_WORD in node:
            return input_ids, chosen


def constrained_english_story(
    model: Any,
    tokenizer: Any,
    prompt_input_ids: Any,
    safe_words: tuple[str, ...],
    positive_words: tuple[str, ...],
    torch: Any,
    word_count: int = 48,
) -> str:
    if word_count < 24:
        raise ValueError("a full story requires at least 24 words")

    input_ids = prompt_input_ids
    generated: list[int] = []
    positive_positions = {word_count // 3, (2 * word_count) // 3, word_count - 2}
    sentence_ends = {7, 15, 23, 31, 39, word_count - 1}

    for word_index in range(word_count):
        candidates = positive_words if word_index in positive_positions else safe_words
        prefix = "" if word_index == 0 else " "
        sequences = [
            tokenizer.encode(prefix + word, add_special_tokens=False)
            for word in candidates
        ]
        trie = build_token_trie(sequences)
        input_ids, chosen = choose_trie_word(model, input_ids, trie, torch)
        generated.extend(chosen)

        if word_index in sentence_ends:
            punctuation = tokenizer.encode(".", add_special_tokens=False)
            punctuation_tensor = torch.tensor([punctuation], device=input_ids.device)
            input_ids = torch.cat((input_ids, punctuation_tensor), dim=1)
            generated.extend(punctuation)

    return tokenizer.decode(generated, skip_special_tokens=True).strip()


def append_fixed_text(
    tokenizer: Any,
    input_ids: Any,
    generated: list[int],
    text: str,
    torch: Any,
) -> Any:
    token_ids = tokenizer.encode(text, add_special_tokens=False)
    token_tensor = torch.tensor([token_ids], device=input_ids.device)
    generated.extend(token_ids)
    return torch.cat((input_ids, token_tensor), dim=1)


def choose_named_word(
    model: Any,
    tokenizer: Any,
    input_ids: Any,
    candidates: tuple[str, ...],
    generated: list[int],
    torch: Any,
) -> tuple[Any, str]:
    sequence_to_word = {
        tuple(tokenizer.encode(" " + word, add_special_tokens=False)): word
        for word in candidates
    }
    trie = build_token_trie([list(sequence) for sequence in sequence_to_word])
    input_ids, chosen = choose_trie_word(model, input_ids, trie, torch)
    generated.extend(chosen)
    return input_ids, sequence_to_word[tuple(chosen)]


def constrained_template_story(
    model: Any,
    tokenizer: Any,
    prompt_input_ids: Any,
    torch: Any,
) -> str:
    input_ids = prompt_input_ids
    generated: list[int] = []

    input_ids = append_fixed_text(tokenizer, input_ids, generated, "once there lived one", torch)
    input_ids, hero = choose_named_word(model, tokenizer, input_ids, HEROES, generated, torch)
    input_ids = append_fixed_text(tokenizer, input_ids, generated, " in the", torch)
    input_ids, place = choose_named_word(model, tokenizer, input_ids, PLACES, generated, torch)

    input_ids = append_fixed_text(
        tokenizer,
        input_ids,
        generated,
        f". the {hero} loved one",
        torch,
    )
    input_ids, item = choose_named_word(model, tokenizer, input_ids, ITEMS, generated, torch)
    input_ids = append_fixed_text(
        tokenizer,
        input_ids,
        generated,
        f". one evening the {item} fell into the",
        torch,
    )
    second_places = tuple(candidate for candidate in PLACES if candidate != place)
    input_ids, second_place = choose_named_word(
        model,
        tokenizer,
        input_ids,
        second_places,
        generated,
        torch,
    )

    input_ids = append_fixed_text(
        tokenizer,
        input_ids,
        generated,
        f". the {hero} felt low but kept hope. the {hero} took one step. one",
        torch,
    )
    helpers = tuple(candidate for candidate in HEROES if candidate != hero)
    input_ids, helper = choose_named_word(
        model,
        tokenizer,
        input_ids,
        helpers,
        generated,
        torch,
    )
    input_ids = append_fixed_text(
        tokenizer,
        input_ids,
        generated,
        f" met the {hero}. the {helper} used one",
        torch,
    )
    input_ids, tool = choose_named_word(model, tokenizer, input_ids, TOOLS, generated, torch)
    append_fixed_text(
        tokenizer,
        input_ids,
        generated,
        (
            f" to lift the {item}. the {hero} felt joy. both felt good. "
            "they went home together."
        ),
        torch,
    )
    return tokenizer.decode(generated, skip_special_tokens=True).strip()
