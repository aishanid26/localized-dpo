# data_pipeline/sandbox_exec.py
from __future__ import annotations

import argparse
import concurrent.futures
import os
import resource
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

from datasets import load_dataset
from tqdm import tqdm

from common.schema import FailureType, SampleRecord, read_jsonl, write_jsonl

# Distinct exit codes emitted by the sandboxed runner
_EXIT_PASS = 0
_EXIT_SYNTAX = 10
_EXIT_ASSERT = 11
_EXIT_RUNTIME = 12

_RUNNER_HARNESS = f"""
import sys
import traceback

program = sys.stdin.read()
try:
    compiled = compile(program, "<solution>", "exec")
except (SyntaxError, IndentationError) as e:
    sys.stderr.write(f"{{type(e).__name__}}: {{e}}\\n")
    sys.exit({_EXIT_SYNTAX})

namespace = {{"__name__": "__main__"}}
try:
    exec(compiled, namespace)
except AssertionError as e:
    sys.stderr.write(f"AssertionError: {{e}}\\n")
    sys.exit({_EXIT_ASSERT})
except BaseException as e:
    sys.stderr.write(f"{{type(e).__name__}}: {{e}}\\n")
    sys.exit({_EXIT_RUNTIME})

sys.exit({_EXIT_PASS})
"""


def _make_preexec_fn(memory_limit_mb: int, cpu_limit_sec: int):
    mem_bytes = memory_limit_mb * 1024 * 1024

    def _limit_resources() -> None:
        for rsrc in (resource.RLIMIT_AS, resource.RLIMIT_DATA):
            try:
                soft, hard = resource.getrlimit(rsrc)
                target = mem_bytes if hard == resource.RLIM_INFINITY else min(mem_bytes, hard)
                resource.setrlimit(rsrc, (target, hard))
            except (ValueError, OSError):
                pass
        try:
            soft, hard = resource.getrlimit(resource.RLIMIT_CPU)
            target = cpu_limit_sec if hard == resource.RLIM_INFINITY else min(cpu_limit_sec, hard)
            resource.setrlimit(resource.RLIMIT_CPU, (target, hard))
        except (ValueError, OSError):
            pass

    return _limit_resources


def build_test_program(code: str, test_setup_code: str, test_list: list[str]) -> str:
    parts = []
    if test_setup_code and test_setup_code.strip():
        parts.append(test_setup_code.strip())
    parts.append(code.strip())
    if test_list:
        parts.append("\n".join(t.strip() for t in test_list if t.strip()))
    return "\n\n".join(parts) + "\n"


def execute_in_sandbox(
    code: str,
    test_setup_code: str,
    test_list: list[str],
    timeout_sec: float = 5.0,
    memory_limit_mb: int = 1024,
) -> tuple[bool, FailureType, str | None]:
    """Execute code + unit tests in an isolated subprocess and classify result."""
    if not code or not code.strip():
        return False, "syntax_error", "Empty code"

    program = build_test_program(code, test_setup_code, test_list)

    with tempfile.TemporaryDirectory() as tmpdir:
        env = {
            "PATH": os.environ.get("PATH", ""),
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", _RUNNER_HARNESS],
                input=program,
                text=True,
                capture_output=True,
                cwd=tmpdir,
                env=env,
                timeout=timeout_sec,
                preexec_fn=_make_preexec_fn(memory_limit_mb, int(timeout_sec) + 2),
            )
        except subprocess.TimeoutExpired:
            return False, "timeout", f"Timed out after {timeout_sec}s"

    stderr = proc.stderr.strip()[:500] if proc.stderr else None

    if proc.returncode == _EXIT_PASS:
        return True, "pass", None
    if proc.returncode == _EXIT_SYNTAX:
        return False, "syntax_error", stderr
    if proc.returncode == _EXIT_ASSERT:
        return False, "wrong_output", stderr
    return False, "runtime_exception", stderr or f"Exited with code {proc.returncode}"


def _eval_worker(args: tuple) -> tuple[int, bool, FailureType, str | None]:
    idx, code, setup_code, test_list, timeout_sec, mem_mb = args
    passed, failure_type, err = execute_in_sandbox(
        code=code,
        test_setup_code=setup_code,
        test_list=test_list,
        timeout_sec=timeout_sec,
        memory_limit_mb=mem_mb,
    )
    return idx, passed, failure_type, err


def label_samples(
    input_path: str | Path,
    output_path: str | Path,
    timeout_sec: float = 5.0,
    memory_limit_mb: int = 1024,
    max_workers: int | None = None,
) -> list[SampleRecord]:
    records = read_jsonl(input_path, SampleRecord)
    ds = load_dataset("google-research-datasets/mbpp", "full", split="train")
    problem_map = {int(row["task_id"]): row for row in ds}

    tasks = []
    for idx, rec in enumerate(records):
        prob = problem_map[rec.task_id]
        tasks.append(
            (
                idx,
                rec.extracted_code,
                prob.get("test_setup_code", ""),
                prob.get("test_list", []),
                timeout_sec,
                memory_limit_mb,
            )
        )

    workers = max_workers or min(8, (os.cpu_count() or 4))
    print(f"[sandbox_exec] Executing {len(tasks)} samples using {workers} workers...")

    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(tqdm(pool.map(_eval_worker, tasks, chunksize=16), total=len(tasks)))

    for idx, passed, failure_type, err in results:
        records[idx].passed = passed
        records[idx].failure_type = failure_type
        records[idx].error_msg = err

    write_jsonl(output_path, records)

    counts = Counter(r.failure_type for r in records)
    print(f"[sandbox_exec] Saved labeled samples to {output_path}")
    print(f"[sandbox_exec] Breakdown: {dict(counts)}")
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Execute sampled solutions in sandbox.")
    parser.add_argument("--input", type=str, required=True)
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--timeout", type=float, default=5.0)
    parser.add_argument("--memory-mb", type=int, default=1024)
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()

    label_samples(
        input_path=args.input,
        output_path=args.output,
        timeout_sec=args.timeout,
        memory_limit_mb=args.memory_mb,
        max_workers=args.workers,
    )


if __name__ == "__main__":
    main()