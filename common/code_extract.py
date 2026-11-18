# common/code_extract.py
from __future__ import annotations

import re

_FENCED_BLOCK_RE = re.compile(
    r"```(?:python|py)?\s*\n(.*?)```",
    re.DOTALL | re.IGNORECASE,
)

_UNCLOSED_FENCE_RE = re.compile(
    r"```(?:python|py)?\s*\n(.*)$",
    re.DOTALL | re.IGNORECASE,
)


def extract_code(raw_text: str) -> str:
    """Extract Python code from an LLM completion."""
    if not raw_text:
        return ""

    text = raw_text.strip()

    #Check for complete markdown code blocks
    matches = _FENCED_BLOCK_RE.findall(text)
    if matches:
        # Prefer blocks that define a function; otherwise take the last block
        def_blocks = [m.strip() for m in matches if "def " in m]
        if def_blocks:
            return "\n\n".join(def_blocks) if len(def_blocks) > 1 else def_blocks[0]
        return matches[-1].strip()

    #Check for unclosed markdown code block (truncated generation)
    unclosed = _UNCLOSED_FENCE_RE.search(text)
    if unclosed:
        return unclosed.group(1).strip()

    # Strip leading prose before first code line.
    lines = text.splitlines()
    code_start = 0
    found_code_start = False
    for idx, line in enumerate(lines):
        stripped = line.lstrip()
        if stripped.startswith(("def ", "import ", "from ", "class ", "@")):
            code_start = idx
            found_code_start = True
            break

    if found_code_start:
        return "\n".join(lines[code_start:]).strip()

    return text


def format_code_completion(code: str) -> str:
    """Canonical completion string used for DPO/SFT training pairs."""
    return f"```python\n{code.strip()}\n```"