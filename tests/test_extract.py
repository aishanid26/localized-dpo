# tests/test_extract.py
from common.code_extract import extract_code
from common.prompts import extract_function_signature


def test_extract_fenced_python():
    raw = "Here is the solution:\n```python\ndef add(a, b):\n    return a + b\n```\nHope that helps!"
    assert extract_code(raw) == "def add(a, b):\n    return a + b"


def test_extract_unclosed_fence():
    raw = "```python\ndef mul(a, b):\n    return a * b"
    assert extract_code(raw) == "def mul(a, b):\n    return a * b"


def test_extract_raw_with_leading_prose():
    raw = "Sure, here is the function:\n\ndef sq(x):\n    return x * x"
    assert extract_code(raw) == "def sq(x):\n    return x * x"


def test_extract_signature_from_mbpp_code():
    code = "import math\ndef helper(x):\n    return x\ndef circle_area(r):\n    return math.pi * r * r"
    sig = extract_function_signature(code, "assert circle_area(2) > 12")
    assert sig == "def circle_area(r):"