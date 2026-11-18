# convert pairs to token ids, region labels and padded batches

import torch
from common.schema import PreferencePair, read_jsonl
from training.losses import PAD
from training.split import region_labels, split_pair

MAX_RESPONSE_TOKENS = 512

def is_chat_formatted(prompt):
    return prompt.lstrip().startswith("<|im_start|>")

# prompt -> token ids
def encode_prompt(tokenizer, prompt):
    if not is_chat_formatted(prompt): # a plain user message gets the tokenizer's chat template applied first
        prompt = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
    return tokenizer(prompt, add_special_tokens=False)["input_ids"] # data pipeline stores formatted chat prompt (system + user + assistant header) so it' s tokenized as-is

def encode_response(tokenizer, response):
    ids = tokenizer(response, add_special_tokens=False)["input_ids"][:MAX_RESPONSE_TOKENS]
    return ids + [tokenizer.eos_token_id]

def encode_pair(tokenizer, pair):
    # one pair = prompt ids + response ids + a region label per response token
    prompt_ids = encode_prompt(tokenizer, pair.prompt)
    chosen_ids = encode_response(tokenizer, pair.chosen)
    rejected_ids = encode_response(tokenizer, pair.rejected)
    p, s = split_pair(chosen_ids, rejected_ids)
    return {"prompt_ids": prompt_ids, "chosen_ids": chosen_ids, "rejected_ids": rejected_ids, "chosen_regions": region_labels(len(chosen_ids), p, s), "rejected_regions": region_labels(len(rejected_ids), p, s)}

# read a pairs_*.jsonl file and encodes every pair
def load_pairs(path, tokenizer):
    return [encode_pair(tokenizer, pair) for pair in read_jsonl(path, PreferencePair)]

# batch B encoded pairs -> 2B padded rows (rows [0, B) chosen, rows [B, 2B) rejected)
def collate(examples, pad_token_id):
    seqs, regions = [], []
    for side in ("chosen", "rejected"):
        for ex in examples:
            seqs.append(ex["prompt_ids"] + ex[f"{side}_ids"])
            regions.append([PAD] * len(ex["prompt_ids"]) + ex[f"{side}_regions"])
    max_len = max(len(seq) for seq in seqs)
    input_ids = torch.full((len(seqs), max_len), pad_token_id, dtype=torch.long) # dim = (2B, L)
    attention_mask = torch.zeros((len(seqs), max_len), dtype=torch.long)
    region_tensor = torch.full((len(seqs), max_len), PAD, dtype=torch.long)
    for i, (seq, reg) in enumerate(zip(seqs, regions)):
        input_ids[i, : len(seq)] = torch.tensor(seq)
        attention_mask[i, : len(seq)] = 1
        region_tensor[i, : len(reg)] = torch.tensor(reg)
    return {"input_ids": input_ids, "attention_mask": attention_mask, "regions": region_tensor}