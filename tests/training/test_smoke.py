# smoke test to run dpo.py (lam = 1 and lam = 0) and sft.py end to end on hand-written pairs 
# using a tiny random model with Qwen2's architecture and a small tokenizer trained on the toy pairs

import json
import math
from pathlib import Path
import pytest
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM
from training import dpo, sft
TOY_PAIRS = Path(__file__).parent / "fixtures" / "toy_pairs.jsonl"
CHAT_TEMPLATE = (  # Qwen's chat format, without the default system prompt
    "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)

@pytest.fixture(scope="module")
def tiny_model_dir(tmp_path_factory):
    """Save a tiny model + tokenizer to a temp folder, so the scripts can load it like a real model."""
    rows = [json.loads(line) for line in TOY_PAIRS.read_text().splitlines()]
    corpus = [row[k] for row in rows for k in ("prompt", "chosen", "rejected")] + ["user assistant\n"]

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator(corpus, trainers.BpeTrainer(
        vocab_size=300, special_tokens=["<|endoftext|>", "<|im_start|>", "<|im_end|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=tok, eos_token="<|im_end|>", pad_token="<|endoftext|>")
    tokenizer.chat_template = CHAT_TEMPLATE
    torch.manual_seed(0)
    config = Qwen2Config(vocab_size=len(tokenizer), hidden_size=32, intermediate_size=64,
                         num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2)
    path = tmp_path_factory.mktemp("tiny_qwen")
    Qwen2ForCausalLM(config).save_pretrained(path)
    tokenizer.save_pretrained(path)
    return path

def read_log(out):
    return [json.loads(line) for line in (out / "log.jsonl").read_text().splitlines()]

def common_args(model_dir, out):
    """All 11 pairs in one batch, one optimizer step per batch, high learning rate, no warmup."""
    return ["--model", str(model_dir), "--pairs", str(TOY_PAIRS), "--out", str(out),
            "--batch-size", "16", "--grad-accum", "1", "--lr", "1e-2",
            "--warmup-ratio", "0", "--max-steps", "30", "--log-every", "5"]

@pytest.mark.parametrize("lam", [1.0, 0.0])
def test_dpo_smoke(tiny_model_dir, tmp_path, lam):
    out = tmp_path / f"dpo_lam{lam}"
    dpo.train(dpo.parse_args(common_args(tiny_model_dir, out) + ["--lam", str(lam), "--beta", "0.5"]))
    log = read_log(out)
    assert log[0]["step"] == 1
    assert math.isclose(log[0]["loss"], math.log(2), abs_tol=1e-4)  
    assert log[-1]["loss"] < log[0]["loss"] - 0.1                   
    assert log[-1]["accuracy"] >= 0.8                               
    assert (out / "adapter_model.safetensors").exists()
    assert json.loads((out / "train_args.json").read_text())["lam"] == lam

def test_sft_smoke(tiny_model_dir, tmp_path):
    out = tmp_path / "sft"
    sft.train(sft.parse_args(common_args(tiny_model_dir, out)))

    losses = [row["loss"] for row in read_log(out) if "loss" in row]
    assert losses[-1] < losses[0]
    assert (out / "adapter_model.safetensors").exists()

def test_sft_deduplicates_passing_solutions():
    assert len(sft.build_sft_dataset(TOY_PAIRS)) == 10