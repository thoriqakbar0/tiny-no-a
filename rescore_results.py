from __future__ import annotations

import json
from pathlib import Path

from no_a_verifier import score_completion


RESULTS_DIR = Path(__file__).parent / "results"


def main() -> None:
    scored_models = []
    for result_path in sorted(RESULTS_DIR.glob("tinystories-*.json")):
        result = json.loads(result_path.read_text())
        pairs = []
        for sample in result["samples"]:
            pairs.append(
                {
                    "prompt": sample["prompt"],
                    "normal": score_completion(sample["prompt"], sample["normal"]),
                    "blocked": score_completion(sample["prompt"], sample["blocked"]),
                }
            )

        scored_models.append(
            {
                "experiment": result["experiment"],
                "normal_mean_reward": sum(pair["normal"]["reward"] for pair in pairs)
                / len(pairs),
                "blocked_mean_reward": sum(pair["blocked"]["reward"] for pair in pairs)
                / len(pairs),
                "pairs": pairs,
            }
        )

    destination = RESULTS_DIR / "verifier-summary.json"
    destination.write_text(json.dumps(scored_models, indent=2) + "\n")
    print(destination)


if __name__ == "__main__":
    main()
