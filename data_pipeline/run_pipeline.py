# data_pipeline/run_pipeline.py
from __future__ import annotations

import argparse
from pathlib import Path

from data_pipeline.build_pairs import run_build_pairs
from data_pipeline.sample_vllm import run_sampling
from data_pipeline.sandbox_exec import label_samples


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full Part 1 data pipeline.")
    parser.add_argument("--model-size", choices=["0.5B", "1.5B"], required=True)
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--n-samples", type=int, default=16)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=None, help="Limit problems for smoke testing")
    parser.add_argument("--skip-sampling", action="store_true")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    raw_path = data_dir / f"raw_samples_{args.model_size}.jsonl"
    labeled_path = data_dir / f"labeled_samples_{args.model_size}.jsonl"

    if not args.skip_sampling:
        run_sampling(
            model_size=args.model_size,
            output_path=raw_path,
            n_samples=args.n_samples,
            temperature=args.temperature,
            seed=args.seed,
            limit=args.limit,
        )

    label_samples(input_path=raw_path, output_path=labeled_path)
    run_build_pairs(
        labeled_path=labeled_path,
        model_size=args.model_size,
        output_dir=data_dir,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()