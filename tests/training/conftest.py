# a tiny random Qwen2-architecture model with LoRA and two toy pairs
import pytest
import torch
from peft import LoraConfig, get_peft_model
from transformers import Qwen2Config, Qwen2ForCausalLM

VOCAB_SIZE = 50

def make_tiny_model():
    torch.manual_seed(0)
    config = Qwen2Config(vocab_size=VOCAB_SIZE, hidden_size=32, intermediate_size=64,
                         num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2)
    model = get_peft_model(Qwen2ForCausalLM(config), LoraConfig(r=4, target_modules=["q_proj", "v_proj"]))
    model.eval()  
    return model

def randomize_lora(model):
    torch.manual_seed(1)
    for name, param in model.named_parameters():
        if "lora_B" in name and ".ref." not in name:
            param.data.normal_(0, 0.5)

@pytest.fixture
def tiny_model():
    return make_tiny_model()

@pytest.fixture
def toy_examples():
    return [
        {"prompt_ids": [11, 12],
         "chosen_ids": [5, 6, 1], "chosen_regions": [0, 1, 2],
         "rejected_ids": [5, 7, 1], "rejected_regions": [0, 1, 2]},
        {"prompt_ids": [13],
         "chosen_ids": [8, 1], "chosen_regions": [1, 2],
         "rejected_ids": [9, 9, 1], "rejected_regions": [1, 1, 2]},
    ]
