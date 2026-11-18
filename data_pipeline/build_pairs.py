# data_pipeline/build_pairs.py
from __future__ import annotations

import argparse
import random
from collections import defaultdict
from pathlib import Path

from rapidfuzz.distance import Levenshtein
from transformers import AutoTokenizer

from common.code_extract import format_code_completion
from common.prompts import MODEL_IDS
from common.schema import PreferencePair, SampleRecord, read_jsonl, write_jsonl


def token_edit_distance(tokens_a: list[int], tokens_b: list[int]) -> int:
    """Exact token-level Levenshtein distance between two lists of token IDs."""
    return int(Levenshtein.distance(tokens_a, tokens_b))


def build_preference_pairs(
    records: list[SampleRecord],
    tokenizer,
    strategy: str,
    seed: int = 42,
) -> list[PreferencePair]:
    if strategy not in ("nearest", "random"):
        raise ValueError(f"Unknown strategy={strategy!r}. Must be 'nearest' or 'random'.")

    rng = random.Random(seed)
    by_task: dict[int, list[SampleRecord]] = defaultdict(list)
    for rec in records:
        by_task[rec.task_id].append(rec)

    pairs: list[PreferencePair] = []
    usable_tasks = 0

    for task_id in sorted(by_task.keys()):
        task_records = by_task[task_id]
        passing = [r for r in task_records if r.passed and r.extracted_code.strip()]
        failing = [r for r in task_records if not r.passed]

        if not passing or not failing:
            continue
        usable_tasks += 1

        # Pre-tokenize passing & failing extracted code once per task
        pass_tokens = {
            r.sample_idx: tokenizer.encode(r.extracted_code, add_special_tokens=False)
            for r in passing
        }
        fail_tokens = {
            r.sample_idx: tokenizer.encode(r.extracted_code, add_special_tokens=False)
            for r in failing
        }

        for fail_rec in failing:
            f_toks = fail_tokens[fail_rec.sample_idx]

            if strategy == "nearest":
                best_pass = None
                best_dist = None
                for pass_rec in passing:
                    dist = token_edit_distance(f_toks, pass_tokens[pass_rec.sample_idx])
                    if best_dist is None or dist < best_dist:
                        best_dist = dist
                        best_pass = pass_rec
                chosen_rec = best_pass
                edit_dist = best_dist
            else:
                chosen_rec = rng.choice(passing)
                edit_dist = token_edit_distance(f_toks, pass_tokens[chosen_rec.sample_idx])

            assert chosen_rec is not None and edit_dist is not None

            chosen_str = format_code_completion(chosen_rec.extracted_code)
            rejected_str = format_code_completion(fail_rec.extracted_code)

            if chosen_str == rejected_str:
                continue

            pairs.append(
                PreferencePair(
                    task_id=task_id,
                    model_size=fail_rec.model_size,
                    pairing_strategy=strategy,
                    prompt=fail_rec.prompt,
                    chosen=chosen_str,
                    rejected=rejected_str,
                    chosen_code=chosen_rec.extracted_code,
                    rejected_code=fail_rec.extracted_code,
                    chosen_sample_idx=chosen_rec.sample_idx,
                    rejected_sample_idx=fail_rec.sample_idx,
                    rejected_failure_type=fail_rec.failure_type,
                    edit_distance=edit_dist,
                )
            )

    avg_dist = (sum(p.edit_distance for p in pairs) / len(pairs)) if pairs else 0.0
    print(
        f"[build_pairs:{strategy}] Usable tasks: {usable_tasks}/{len(by_task)} | "
        f"Total pairs: {len(pairs)} | Mean token edit distance: {avg_dist:.2f}"
    )
    return pairs


def run_build_pairs(
    labeled_path: str | Path,
    model_size: str,
    output_dir: str | Path = "data",
    seed: int = 42,
) -> tuple[list[PreferencePair], list[PreferencePair]]:
    records = read_jsonl(labeled_path, SampleRecord)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_IDS[model_size])

    output_dir = Path(output_dir)
    nearest_pairs = build_preference_pairs(records, tokenizer, strategy="nearest", seed=seed)
    random_pairs = build_preference_pairs(records, tokenizer, strategy="random", seed=seed)

    nearest_path = output_dir / f"pairs_{model_size}_nearest.jsonl"
    random_path = output_dir / f"pairs_{model_size}_random.jsonl"

    write_jsonl(nearest_path, nearest_pairs)
    write_jsonl(random_path, random_pairs)
    print(f"[build_pairs] Wrote {nearest_path} and {random_path}")
    return nearest_pairs, random_pairs


def main() -> None:
    parser = argparse.ArgumentParser(description="Build nearest & random preference pairs.")
    parser.add_argument("--input", type=str, required=True, help="Path to labeled_samples_*.jsonl")
    parser.add_argument("--model-size", choices=["0.5B", "1.5B"], required=True)
    parser.add_argument("--output-dir", type=str, default="data")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    run_build_pairs(
        labeled_path=args.input,
        model_size=args.model_size,
        output_dir=args.output_dir,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()