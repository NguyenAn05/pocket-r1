"""CLI to play live Heads-Up NLHE matches against the public Slumbot CFR/GTO API."""

from __future__ import annotations

import argparse
import json

from pocket_r1.agents import MockSLMAgent, SLMAgent, create_bot
from pocket_r1.eval.slumbot_arena import run_slumbot_match


def main() -> None:
    parser = argparse.ArgumentParser(description="Play live HU-NLHE hands against Slumbot API.")
    parser.add_argument(
        "--backend",
        type=str,
        default="openai_compatible",
        choices=["openai_compatible", "mock", "tag", "gto_mdf"],
    )
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-4B-exp5-verifiable-120-rp115")
    parser.add_argument("--base-url", type=str, default="http://127.0.0.1:8000/v1")
    parser.add_argument("--repetition-penalty", type=float, default=1.15)
    parser.add_argument("--hands", type=int, default=200)
    parser.add_argument("--experiment-name", type=str, default="exp5_v3_vs_slumbot")
    parser.add_argument("--output-dir", type=str, default="reports/slumbot_exp5_v3")
    args = parser.parse_args()

    if args.backend == "mock":
        hero = MockSLMAgent(seed=42)
    elif args.backend in {"tag", "gto_mdf"}:
        hero = create_bot(args.backend, seed=42, equity_samples=50)
    else:
        hero = SLMAgent(
            model_name=args.model,
            base_url=args.base_url,
            temperature=0.0,
            max_tokens=512,
            repetition_penalty=args.repetition_penalty,
            few_shot=True,
            enable_thinking=False,
        )

    _, report = run_slumbot_match(
        hero=hero,
        num_hands=args.hands,
        output_dir=args.output_dir,
        experiment_name=args.experiment_name,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
