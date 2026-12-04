"""End-to-end CLI to build verified Cold-start SFT + Masked Step Infilling datasets."""

from __future__ import annotations

import argparse
import json

from pocket_r1.data import build_sft_splits, synthesize_gym_dataset
from pocket_r1.data.pokerbench_adapter import load_pokerbench_hf


def main() -> None:
    parser = argparse.ArgumentParser(description="Build verified Cold-start SFT + FIM datasets.")
    parser.add_argument("--env", type=str, default="hu_nlhe", choices=["leduc", "hu_nlhe"])
    parser.add_argument("--target-examples", type=int, default=12000)
    parser.add_argument("--pokerbench-examples", type=int, default=0, help="Stream real GTO spots from RZ412/PokerBench")
    parser.add_argument("--multi-stack", action="store_true", help="Sample 50-200BB stacks in Gym synthesis")
    parser.add_argument("--base-seed", type=int, default=700000)
    parser.add_argument("--fim-ratio", type=float, default=0.25)
    parser.add_argument("--val-ratio", type=float, default=0.05)
    parser.add_argument("--equity-samples", type=int, default=64)
    parser.add_argument("--output-dir", type=str, default="data/sft/processed")
    parser.add_argument(
        "--eval-suite",
        type=str,
        default="data/eval_suites/hu_nlhe_heldout_v1.jsonl",
    )
    args = parser.parse_args()

    print(f"Synthesizing {args.target_examples} verified {args.env} Gym examples (seed={args.base_seed})...")
    raw_examples = synthesize_gym_dataset(
        env_name=args.env,
        target_examples=args.target_examples,
        base_seed=args.base_seed,
        equity_samples=args.equity_samples,
        multi_stack=args.multi_stack,
        inject_hud=True,
    )
    if args.pokerbench_examples > 0 and args.env == "hu_nlhe":
        print(f"Streaming {args.pokerbench_examples} real GTO Solver spots from RZ412/PokerBench...")
        pb_examples = load_pokerbench_hf(max_examples=args.pokerbench_examples, seed=args.base_seed + 200000)
        print(f"Loaded {len(pb_examples)} verified GTO PokerBench examples!")
        raw_examples.extend(pb_examples)

    stats = build_sft_splits(
        examples=raw_examples,
        output_dir=args.output_dir,
        eval_suite_path=args.eval_suite if args.env == "hu_nlhe" else None,
        val_ratio=args.val_ratio,
        fim_ratio=args.fim_ratio,
        seed=args.base_seed,
    )
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
