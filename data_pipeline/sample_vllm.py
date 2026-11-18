# data_pipeline/sample_vllm.py
from __future__ import annotations

import argparse
from pathlib import Path

from datasets import load_dataset
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

from common.code_extract import extract_code
from common.prompts import MODEL_IDS, build_mbpp_user_message, format_chat_prompt
from common.schema import SampleRecord, write_jsonl


def run_sampling(
    model_size: str,
    output_path: str | Path,
    n_samples: int = 16,
    temperature: float = 0.8,
    max_tokens: int = 512,
    seed: int = 42,
    limit: int | None = None,
    gpu_memory_utilization: float = 0.9,
) -> list[SampleRecord]:
    if model_size not in MODEL_IDS:
        raise ValueError(f"Unknown model_size={model_size!r}. Expected one of {list(MODEL_IDS)}")

    model_id = MODEL_IDS[model_size]
    print(f"[sample_vllm] Loading MBPP train split...")
    ds = load_dataset("google-research-datasets/mbpp", "full", split="train")
    if limit is not None:
        ds = ds.select(range(min(limit, len(ds))))

    print(f"[sample_vllm] Loading tokenizer & formatting {len(ds)} prompts for {model_id}...")
    tokenizer = AutoTokenizer.from_pretrained(model_id)

    prompts: list[str] = []
    task_ids: list[int] = []
    for item in ds:
        user_msg = build_mbpp_user_message(item)
        prompts.append(format_chat_prompt(user_msg, tokenizer))
        task_ids.append(int(item["task_id"]))

    print(f"[sample_vllm] Starting vLLM ({model_id}), n={n_samples}, temp={temperature}...")
    llm = LLM(
        model=model_id,
        dtype="bfloat16",
        gpu_memory_utilization=gpu_memory_utilization,
        seed=seed,
    )
    sampling_params = SamplingParams(
        n=n_samples,
        temperature=temperature,
        top_p=0.95,
        max_tokens=max_tokens,
        seed=seed,
    )

    outputs = llm.generate(prompts, sampling_params)

    records: list[SampleRecord] = []
    for task_id, prompt, req_out in zip(task_ids, prompts, outputs):
        for idx, completion in enumerate(req_out.outputs):
            raw_text = completion.text
            code = extract_code(raw_text)
            records.append(
                SampleRecord(
                    task_id=task_id,
                    model_size=model_size,
                    sample_idx=idx,
                    prompt=prompt,
                    raw_output=raw_text,
                    extracted_code=code,
                    passed=False,            
                    failure_type="syntax_error",
                    error_msg=None,
                )
            )

    write_jsonl(output_path, records)
    print(f"[sample_vllm] Saved {len(records)} raw samples to {output_path}")
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Sample MBPP solutions with vLLM.")
    parser.add_argument("--model-size", choices=["0.5B", "1.5B"], required=True)
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--n-samples", type=int, default=16)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=None, help="Optional problem limit for smoke test")
    args = parser.parse_args()

    out = args.output or f"data/raw_samples_{args.model_size}.jsonl"
    run_sampling(
        model_size=args.model_size,
        output_path=out,
        n_samples=args.n_samples,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        seed=args.seed,
        limit=args.limit,
    )


if __name__ == "__main__":
    main()