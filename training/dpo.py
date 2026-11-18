# train standard DPO (lam = 1) or localized DPO (lam < 1) with a LoRA adapter

import argparse
import json
import math
import random
from functools import partial
from pathlib import Path
import torch
from peft import LoraConfig, get_peft_model
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup
from training.data import collate, load_pairs
from training.logratios import per_token_logratios
from training.losses import PAD, localized_dpo_loss

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="Qwen/Qwen2.5-Coder-0.5B-Instruct", help="HF model id or local path")
    p.add_argument("--pairs", required=True, help="pairs_*.jsonl file")
    p.add_argument("--out", required=True, help="output folder for the adapter and logs")
    p.add_argument("--lam", type=float, default=1.0, help="suffix weight; 1.0 = standard DPO")
    p.add_argument("--beta", type=float, default=0.1)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--max-steps", type=int, default=-1, help="stop after this many optimizer steps (-1 = use epochs)")
    p.add_argument("--batch-size", type=int, default=4, help="pairs per forward pass")
    p.add_argument("--grad-accum", type=int, default=4, help="forward passes per optimizer step")
    p.add_argument("--warmup-ratio", type=float, default=0.1)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--grad-checkpointing", action="store_true", help="trade speed for memory")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log-every", type=int, default=10)
    return p.parse_args(argv)

def pick_device():
    if torch.cuda.is_available():
        bf16_ok = torch.cuda.get_device_capability()[0] >= 8  
        return torch.device("cuda"), torch.bfloat16 if bf16_ok else torch.float32
    if torch.backends.mps.is_available():
        return torch.device("mps"), torch.float32
    return torch.device("cpu"), torch.float32

# load base model and add LoRA adapter (adapter off = ref model)
def build_model(args, device, dtype):
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    base = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype)
    if args.grad_checkpointing:
        base.gradient_checkpointing_enable()
        base.enable_input_require_grads()
    lora = LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.0, target_modules=LORA_TARGETS, task_type="CAUSAL_LM")
    model = get_peft_model(base, lora).to(device)
    return model, tokenizer

def batch_metrics(loss, margin, rho_w, rho_l, regions_w, regions_l): # to watch during training)
    return {"loss": loss.item(), "margin": margin.mean().item(), "accuracy": (margin > 0).float().mean().item(), "chosen_logratio": (rho_w * (regions_w != PAD)).sum(-1).mean().item(), "rejected_logratio": (rho_l * (regions_l != PAD)).sum(-1).mean().item()}

def train(args):
    # random seeds so the training run is reproducible
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    # set up model+tokenizer, print trainable params load pairs.
    device, dtype = pick_device()
    model, tokenizer = build_model(args, device, dtype)
    model.print_trainable_parameters()
    examples = load_pairs(args.pairs, tokenizer)
    # split the examples into batches
    loader = DataLoader(examples, batch_size=args.batch_size, shuffle=True, collate_fn=partial(collate, pad_token_id=tokenizer.pad_token_id))
    # gradient acc processes many smaller batches before updating the model (to simulate larger batch size) so calc #batches that make 1 optimizer step
    steps_per_epoch = math.ceil(len(loader) / args.grad_accum)
    # sets training dur and passes the params that will be updated
    total_steps = args.max_steps if args.max_steps > 0 else steps_per_epoch * args.epochs
    print(f"{len(examples)} pairs, {device}, {total_steps} optimizer steps")
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr)
    # adjusts the learning rate gradually, first warm up, then decr linearly to 0
    scheduler = get_linear_schedule_with_warmup(optimizer, int(args.warmup_ratio * total_steps), total_steps)
    # sets up output dir+files for saving the training config+metrics and puts model in training mode
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "train_args.json").write_text(json.dumps(vars(args), indent=2))
    log_file = open(out / "log.jsonl", "w")
    model.train()
    # step = actual optimizer updates, micro_step = individual batches processed, window = temp storage of metrics
    step, micro_step, window = 0, 0, []
    # for each batch, compute per-token log-ratios (adapter on/off) and the localized DPO loss, acc gradients over grad_accum batches, update the LoRA weights once
    # log avged metrics periodically, repeat over epochs (pairs reshuffled into new batches each epoch) until total_steps updates
    while step < total_steps:
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            rho_w, rho_l, regions_w, regions_l = per_token_logratios(model, batch)
            loss, margin = localized_dpo_loss(rho_w, rho_l, regions_w, regions_l, args.beta, args.lam)
            (loss / args.grad_accum).backward() # acc gradients across batches before updating model
            window.append(batch_metrics(loss, margin, rho_w.detach(), rho_l.detach(), regions_w, regions_l)) # saves batch's metrics to average later
            micro_step += 1
            if micro_step % args.grad_accum != 0: # process grad_accum batches before updating model
                continue
            torch.nn.utils.clip_grad_norm_(trainable, 1.0) # controls large gradients
            optimizer.step()
            scheduler.step() # update lr
            optimizer.zero_grad()
            step += 1
            if step == 1 or step % args.log_every == 0 or step == total_steps: # log metrics on the first step, every log_every steps, the final step
                row = {"step": step, "lr": scheduler.get_last_lr()[0]}
                row.update({k: sum(m[k] for m in window) / len(window)for k in window[0]}) # avgs each metric (loss, margin, accuracy, etc.) over the batches
                print(json.dumps({ k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()})) # print to term
                log_file.write(json.dumps(row) + "\n") #save to log file
                log_file.flush()
                window = []
            if step >= total_steps:
                break
    # save the trained LoRA adapter and tokenizer
    model.save_pretrained(out)
    tokenizer.save_pretrained(out)
    log_file.close()

if __name__ == "__main__":
    train(parse_args())