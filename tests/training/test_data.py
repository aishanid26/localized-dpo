# encode_prompt must reproduce the sampling prompt exactly (no second chat template)
from transformers import AutoTokenizer
from tests.training.test_smoke import TOY_PAIRS, tiny_model_dir  
from training.data import encode_prompt, encode_pair, is_chat_formatted
from common.schema import PreferencePair, read_jsonl

def test_toy_prompts_are_formatted_like_the_pipeline():
    pairs = read_jsonl(TOY_PAIRS, PreferencePair)
    assert all(is_chat_formatted(p.prompt) for p in pairs)

def test_formatted_prompt_is_tokenized_as_is(tiny_model_dir):
    tok = AutoTokenizer.from_pretrained(tiny_model_dir)
    prompt = read_jsonl(TOY_PAIRS, PreferencePair)[0].prompt
    ids = encode_prompt(tok, prompt)
    assert tok.decode(ids) == prompt                                   
    assert ids.count(tok.convert_tokens_to_ids("<|im_start|>")) == 3   

def test_plain_prompt_gets_the_chat_template(tiny_model_dir):
    tok = AutoTokenizer.from_pretrained(tiny_model_dir)
    text = tok.decode(encode_prompt(tok, "Write add_one."))
    assert text == "<|im_start|>user\nWrite add_one.<|im_end|>\n<|im_start|>assistant\n"

def test_response_ends_with_end_of_turn(tiny_model_dir):
    tok = AutoTokenizer.from_pretrained(tiny_model_dir)
    ex = encode_pair(tok, read_jsonl(TOY_PAIRS, PreferencePair)[0])
    assert ex["chosen_ids"][-1] == tok.eos_token_id == ex["rejected_ids"][-1]