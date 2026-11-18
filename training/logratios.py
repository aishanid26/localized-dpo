# log ratios per token given by rho_t = log pi_theta(y_t | x, y_<t) - log pi_ref(y_t | x, y_<t)

import torch
import torch.nn.functional as F

# log p(token t | tokens before t) for every pos
def token_logprobs(model, input_ids, attention_mask):
    logits = model(input_ids=input_ids, attention_mask=attention_mask).logits # (N, L, vocab)
    logits = logits[:, :-1, :].float() # pred at t-1 is for token t
    targets = input_ids[:, 1:]
    logp = -F.cross_entropy(logits.transpose(1, 2), targets, reduction="none") # (N, L-1)
    return F.pad(logp, (1, 0), value=0.0) # col t holds token t's log prob


def per_token_logratios(model, batch): # model = PEFT model with a LoRA adapter, batch = collate's output
    input_ids, attention_mask = batch["input_ids"], batch["attention_mask"]
    policy_logp = token_logprobs(model, input_ids, attention_mask) # adapter on => pi_theta
    with torch.no_grad(), model.disable_adapter(): # adapter off => pi_ref
        ref_logp = token_logprobs(model, input_ids, attention_mask)
    rho = policy_logp - ref_logp
    B = input_ids.shape[0] // 2   
    regions = batch["regions"]
    return rho[:B], rho[B:], regions[:B], regions[B:] # shape = (B, L) for all