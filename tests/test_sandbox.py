# tests/test_sandbox.py
import pytest
from datasets import load_dataset

from data_pipeline.sandbox_exec import execute_in_sandbox


def test_sandbox_pass():
    ok, label, err = execute_in_sandbox(
        code="def add(a, b):\n    return a + b",
        test_setup_code="",
        test_list=["assert add(1, 2) == 3", "assert add(-1, 1) == 0"],
    )
    assert ok is True
    assert label == "pass"
    assert err is None


def test_sandbox_syntax_error():
    ok, label, _ = execute_in_sandbox(
        code="def add(a, b)\n    return a + b",
        test_setup_code="",
        test_list=["assert add(1, 2) == 3"],
    )
    assert ok is False
    assert label == "syntax_error"


def test_sandbox_wrong_output():
    ok, label, _ = execute_in_sandbox(
        code="def add(a, b):\n    return a - b",
        test_setup_code="",
        test_list=["assert add(1, 2) == 3"],
    )
    assert ok is False
    assert label == "wrong_output"


def test_sandbox_runtime_exception():
    ok, label, _ = execute_in_sandbox(
        code="def add(a, b):\n    return 1 / 0",
        test_setup_code="",
        test_list=["assert add(1, 2) == 3"],
    )
    assert ok is False
    assert label == "runtime_exception"


def test_sandbox_timeout():
    ok, label, _ = execute_in_sandbox(
        code="def add(a, b):\n    while True:\n        pass",
        test_setup_code="",
        test_list=["assert add(1, 2) == 3"],
        timeout_sec=1.0,
    )
    assert ok is False
    assert label == "timeout"


def test_mbpp_ground_truth_sanity():
    """Verify the sandbox passes on MBPP's ground-truth reference solutions (first 25)."""
    ds = load_dataset("google-research-datasets/mbpp", "full", split="train").select(range(25))
    passed = 0
    for row in ds:
        ok, _, _ = execute_in_sandbox(
            code=row["code"],
            test_setup_code=row.get("test_setup_code", ""),
            test_list=row["test_list"],
            timeout_sec=5.0,
        )
        if ok:
            passed += 1
    assert passed >= 24, f"Expected almost all ground-truth MBPP solutions to pass, got {passed}/25"