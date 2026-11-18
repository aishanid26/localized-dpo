# common/prompts.py
from __future__ import annotations

import ast
import re
from typing import Any

MODEL_IDS = {
    "0.5B": "Qwen/Qwen2.5-Coder-0.5B-Instruct",
    "1.5B": "Qwen/Qwen2.5-Coder-1.5B-Instruct",
}


def extract_function_signature(reference_code: str, example_assert: str) -> str:
    """
    Extract the target `def func_name(...):` signature from MBPP's reference code.
    Falls back to the first `def` if the assert name cannot be matched.
    """
    lines = reference_code.splitlines()

    # Try to guess the target function name 
    called_names = set(re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(", example_assert))

    try:
        tree = ast.parse(reference_code)
        func_defs = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
        target_node = None
        for node in func_defs:
            if node.name in called_names:
                target_node = node
                break
        if target_node is None and func_defs:
            target_node = func_defs[-1]

        if target_node is not None:
            # Slice lines from `def ...` up to the line containing the closing `:`
            start = target_node.lineno - 1
            # First body statement starts after the signature header
            first_body_line = target_node.body[0].lineno - 1
            sig_lines = []
            for i in range(start, first_body_line):
                sig_lines.append(lines[i])
                if lines[i].rstrip().endswith(":"):
                    break
            sig = "\n".join(sig_lines).strip()
            if sig:
                return sig
    except SyntaxError:
        pass

    for line in lines:
        if line.lstrip().startswith("def "):
            return line.strip()
    return ""


def build_mbpp_user_message(problem: dict[str, Any]) -> str:
    """
    Build the raw user prompt for an MBPP item:
      description + function signature + one example assert.
    """
    description = problem["text"].strip()
    example_assert = problem["test_list"][0].strip() if problem.get("test_list") else ""
    signature = extract_function_signature(problem.get("code", ""), example_assert)

    parts = [
        "Write a Python function to solve the following problem. "
        "Provide only the Python code inside a ```python code block.",
        f"\nProblem:\n{description}",
    ]
    if signature:
        parts.append(f"\nFunction signature:\n```python\n{signature}\n```")
    if example_assert:
        parts.append(f"\nExample test:\n```python\n{example_assert}\n```")

    return "\n".join(parts)


def format_chat_prompt(user_message: str, tokenizer: Any) -> str:
    """Apply Qwen2.5-Coder-Instruct's chat template."""
    messages = [
        {
            "role": "system",
            "content": "You are an expert Python programmer. Write clean, correct Python code.",
        },
        {"role": "user", "content": user_message},
    ]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )