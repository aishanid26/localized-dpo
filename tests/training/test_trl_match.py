# our standard DPO loss must = TRL's DPOTrainer loss on the same model and batch
import pytest
trl = pytest.importorskip("trl")
from datasets import Dataset
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast
from tests.training.conftest import VOCAB_SIZE, randomize_lora
from training.data import collate
from training.logratios import per_token_logratios
from training.losses import PAD, standard_dpo_loss

def make_tiny_tokenizer():
    """Word-level tokenizer over 't0'..'t49'; only needed so DPOTrainer can be constructed."""
    vocab = {f"t{i}": i for i in range(VOCAB_SIZE)}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="t0"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    return PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="t0", eos_token="t1")

def test_standard_dpo_matches_trl(tiny_model, toy_examples):
    args = trl.DPOConfig(output_dir="/tmp/trl_match", beta=0.1, report_to=[],
                         per_device_train_batch_size=2, bf16=False, use_cpu=True)
    dummy = Dataset.from_dict({"prompt": ["t11"], "chosen": [" t5"], "rejected": [" t6"]})
    trainer = trl.DPOTrainer(model=tiny_model, args=args, train_dataset=dummy,
                             processing_class=make_tiny_tokenizer())
    randomize_lora(tiny_model)
    tiny_model.eval()
    batch = collate(toy_examples, pad_token_id=0)
    ours, _ = standard_dpo_loss(*per_token_logratios(tiny_model, batch), beta=0.1)
    trl_inputs = {"input_ids": batch["input_ids"], "attention_mask": batch["attention_mask"],
                  "completion_mask": (batch["regions"] != PAD).long()}
    theirs = trainer.compute_loss(tiny_model, trl_inputs)

    assert abs(ours.item() - theirs.item()) < 1e-5
