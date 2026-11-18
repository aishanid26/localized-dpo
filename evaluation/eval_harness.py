from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
from typing import Dict, List, Optional, Set

from datasets import load_dataset
from evalplus.data import get_human_eval_plus, get_mbpp_plus
from transformers import AutoModelForCausalLM, AutoTokenizer

from common.code_extract import extract_code
from common.prompts import MODEL_IDS, format_chat_prompt


def get_mbpp_train_val_ids() -> Set[int]:
    """
    Load HF MBPP (`full` config) train (374) + validation (90) task_ids
    so we drop any MBPP/MBPP+ problem that overlaps train/val.
    """
    train_ds = load_dataset("google-research-datasets/mbpp", "full", split="train")
    val_ds = load_dataset("google-research-datasets/mbpp", "full", split="validation")
    return {int(r["task_id"]) for r in train_ds} | {int(r["task_id"]) for r in val_ds}


def parse_mbpp_numeric_id(task_id: str) -> int:
    return int(task_id.split("/")[-1])


def filter_mbpp_problems(problems: dict, excluded_ids: Set[int]) -> tuple[dict, list[str]]:
    kept = {}
    dropped = []
    for tid, prob in problems.items():
        if parse_mbpp_numeric_id(tid) in excluded_ids:
            dropped.append(tid)
        else:
            kept[tid] = prob
    return kept, dropped


def build_eval_user_message(raw_problem_prompt: str, dataset_name: str) -> str:
    """
    Format HumanEval/MBPP problems to match the exact instruction style in
    `common/prompts.py` so trained models see the same prompt format.
    """
    if dataset_name == "humaneval":
        return (
            "Write a Python function to solve the following problem. "
            "Provide only the Python code inside a ```python code block.\n\n"
            f"Complete the following Python code:\n```python\n{raw_problem_prompt.strip()}\n```"
        )
    return (
        "Write a Python function to solve the following problem. "
        "Provide only the Python code inside a ```python code block.\n\n"
        f"Problem:\n{raw_problem_prompt.strip()}"
    )


def is_lora_checkpoint(checkpoint_path: Optional[str]) -> bool:
    if not checkpoint_path:
        return False
    return (Path(checkpoint_path) / "adapter_config.json").exists()


def generate_with_vllm(
    base_model: str,
    checkpoint_path: Optional[str],
    templated_prompts: List[str],
    max_new_tokens: int,
    tp: int,
) -> List[str]:
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    lora_mode = is_lora_checkpoint(checkpoint_path)
    model_to_load = base_model if (checkpoint_path is None or lora_mode) else checkpoint_path

    llm = LLM(
        model=model_to_load,
        tensor_parallel_size=tp,
        enable_lora=lora_mode,
        max_lora_rank=64,
    )
    lora_req = LoRARequest("adapter", 1, checkpoint_path) if lora_mode else None
    sampling_params = SamplingParams(n=1, temperature=0.0, max_tokens=max_new_tokens)

    outputs = llm.generate(templated_prompts, sampling_params, lora_request=lora_req)
    return [out.outputs[0].text for out in outputs]


def generate_with_hf(
    base_model: str,
    checkpoint_path: Optional[str],
    tokenizer,
    templated_prompts: List[str],
    max_new_tokens: int,
    batch_size: int = 8,
) -> List[str]:
    import torch

    lora_mode = is_lora_checkpoint(checkpoint_path)
    model_to_load = base_model if (checkpoint_path is None or lora_mode) else checkpoint_path

    if torch.cuda.is_available():
        device = "cuda"
        dtype = torch.bfloat16
    elif torch.backends.mps.is_available():
        device = "mps"
        dtype = torch.float16
    else:
        device = "cpu"
        dtype = torch.float32

    model = AutoModelForCausalLM.from_pretrained(model_to_load, torch_dtype=dtype)
    if lora_mode:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, checkpoint_path)
    model.to(device)
    model.eval()

    orig_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    generations: List[str] = []
    for i in range(0, len(templated_prompts), batch_size):
        batch_prompts = templated_prompts[i : i + batch_size]
        inputs = tokenizer(batch_prompts, return_tensors="pt", padding=True).to(device)
        prompt_len = inputs["input_ids"].shape[1]

        with torch.no_grad():
            out_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )

        for seq in out_ids:
            new_tokens = seq[prompt_len:]
            generations.append(tokenizer.decode(new_tokens, skip_special_tokens=True))

    tokenizer.padding_side = orig_padding_side
    return generations


def generate_samples(
    problems: dict,
    dataset_name: str,
    tokenizer,
    backend: str,
    base_model: str,
    checkpoint_path: Optional[str],
    max_new_tokens: int,
    tp: int,
    batch_size: int,
) -> List[dict]:
    task_ids = list(problems.keys())
    user_prompts = [
        build_eval_user_message(problems[tid]["prompt"], dataset_name)
        for tid in task_ids
    ]
    templated_prompts = [format_chat_prompt(up, tokenizer) for up in user_prompts]

    if backend == "vllm":
        raw_outputs = generate_with_vllm(
            base_model, checkpoint_path, templated_prompts, max_new_tokens, tp
        )
    else:
        raw_outputs = generate_with_hf(
            base_model, checkpoint_path, tokenizer, templated_prompts, max_new_tokens, batch_size
        )

    records = []
    for tid, uprompt, raw_text in zip(task_ids, user_prompts, raw_outputs):
        records.append({
            "task_id": tid,
            "solution": extract_code(raw_text),
            "raw_output": raw_text,
            "prompt": uprompt,
        })
    return records


def run_evalplus_evaluate(dataset: str, samples_path: Path) -> Path:
    cmd = [
        sys.executable, "-m", "evalplus.evaluate",
        "--dataset", dataset,
        "--samples", str(samples_path),
    ]
    subprocess.run(cmd, check=True)
    for candidate in (
        samples_path.with_name(f"{samples_path.stem}_eval_results.json"),
        samples_path.with_name(f"{samples_path.name}_eval_results.json"),
    ):
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Expected EvalPlus output JSON next to {samples_path}")


def summarize_eval_results(
    eval_results_path: Path,
    allowed_task_ids: Optional[Set[str]] = None,
) -> dict:
    data = json.loads(eval_results_path.read_text(encoding="utf-8"))
    eval_map = data["eval"]

    base_outcomes: Dict[str, int] = {}
    plus_outcomes: Dict[str, int] = {}

    for tid, entries in eval_map.items():
        if allowed_task_ids is not None and tid not in allowed_task_ids:
            continue
        res = entries[0]
        base_pass = int(res["base_status"] == "pass")
        plus_pass = int(res["base_status"] == "pass" and res["plus_status"] == "pass")
        base_outcomes[tid] = base_pass
        plus_outcomes[tid] = plus_pass

    n = len(base_outcomes)
    return {
        "n_problems": n,
        "base_pass_at_1": (sum(base_outcomes.values()) / n) if n else 0.0,
        "plus_pass_at_1": (sum(plus_outcomes.values()) / n) if n else 0.0,
        "base_outcomes": base_outcomes,
        "plus_outcomes": plus_outcomes,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", choices=["0.5B", "1.5B"], required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--checkpoint", default=None, help="LoRA adapter dir or merged model dir (omit for untuned)")
    parser.add_argument("--backend", choices=["hf", "vllm"], default="hf")
    parser.add_argument("--out-dir", default="results/eval_runs")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--tp", type=int, default=1)
    args = parser.parse_args()

    base_model = MODEL_IDS[args.size]
    run_dir = Path(args.out_dir) / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(base_model)

    # 1. HumanEval & HumanEval+
    he_problems = get_human_eval_plus()
    he_samples = generate_samples(
        he_problems, "humaneval", tokenizer, args.backend,
        base_model, args.checkpoint, args.max_new_tokens, args.tp, args.batch_size,
    )
    he_samples_path = run_dir / "humaneval_samples.jsonl"
    he_samples_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in he_samples) + "\n",
        encoding="utf-8",
    )
    he_eval_json = run_evalplus_evaluate("humaneval", he_samples_path)
    he_summary = summarize_eval_results(he_eval_json)

    # 2. MBPP & MBPP+ (drop any problem in HF MBPP train or validation splits)
    excluded_ids = get_mbpp_train_val_ids()
    mbpp_all = get_mbpp_plus()
    mbpp_filtered, dropped_tids = filter_mbpp_problems(mbpp_all, excluded_ids)
    print(f"MBPP+: total={len(mbpp_all)}, kept={len(mbpp_filtered)}, dropped_overlap={len(dropped_tids)}")

    mbpp_samples = generate_samples(
        mbpp_all, "mbpp", tokenizer, args.backend,
        base_model, args.checkpoint, args.max_new_tokens, args.tp, args.batch_size,
    )
    mbpp_samples_path = run_dir / "mbpp_samples.jsonl"
    mbpp_samples_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in mbpp_samples) + "\n",
        encoding="utf-8",
    )
    mbpp_eval_json = run_evalplus_evaluate("mbpp", mbpp_samples_path)
    mbpp_summary = summarize_eval_results(mbpp_eval_json, allowed_task_ids=set(mbpp_filtered.keys()))

    summary = {
        "run_name": args.run_name,
        "base_model": base_model,
        "checkpoint": args.checkpoint,
        "mbpp_dropped_overlap_ids": dropped_tids,
        "benchmarks": {
            "humaneval": {
                "n": he_summary["n_problems"],
                "pass_at_1": he_summary["base_pass_at_1"],
                "outcomes": he_summary["base_outcomes"],
            },
            "humaneval_plus": {
                "n": he_summary["n_problems"],
                "pass_at_1": he_summary["plus_pass_at_1"],
                "outcomes": he_summary["plus_outcomes"],
            },
            "mbpp": {
                "n": mbpp_summary["n_problems"],
                "pass_at_1": mbpp_summary["base_pass_at_1"],
                "outcomes": mbpp_summary["base_outcomes"],
            },
            "mbpp_plus": {
                "n": mbpp_summary["n_problems"],
                "pass_at_1": mbpp_summary["plus_pass_at_1"],
                "outcomes": mbpp_summary["plus_outcomes"],
            },
        },
    }

    out_summary_path = run_dir / "summary.json"
    out_summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\n=== Results for {args.run_name} ===")
    for bname, bdata in summary["benchmarks"].items():
        print(f"  {bname:15s} (n={bdata['n']}): {bdata['pass_at_1']*100:.2f}%")
    print(f"Saved full summary -> {out_summary_path}")


if __name__ == "__main__":
    main()
