from __future__ import annotations

import argparse
from pathlib import Path


def export_checkpoint(checkpoint_path: Path, base_model_path: Path, output: Path) -> None:
    """Convert one training checkpoint into a portable Hugging Face directory."""

    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, PreTrainedTokenizerFast

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state_dict = checkpoint.get("model")
    if not isinstance(state_dict, dict):
        raise TypeError("checkpoint is missing its model state dictionary")

    config = AutoConfig.from_pretrained(base_model_path)
    model = AutoModelForCausalLM.from_config(config)
    model.load_state_dict(state_dict)
    tokenizer = PreTrainedTokenizerFast.from_pretrained(base_model_path)

    output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output, safe_serialization=True)
    tokenizer.save_pretrained(output)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("base_model", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export_checkpoint(args.checkpoint, args.base_model, args.output)


if __name__ == "__main__":
    main()
