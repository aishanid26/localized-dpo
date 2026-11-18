# rejection-sampling SFT baseline (fine-tune on passing solutions only with a LoRA adapter) reading the same pair file as DPO and keeping unique passing solutions only
import argparse
import json
from pathlib import Path
import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoTokenizer
from trl import SFTConfig, SFTTrainer
from common.schema import PreferencePair, read_jsonl
from training.data import is_chat_formatted 
from training.dpo import LORA_TARGETS

def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="Qwen/Qwen2.5-Coder-0.5B-Instruct", help="HF model id or local path")
    p.add_argument("--pairs", required=True, help="pairs_*.jsonl file (only `chosen` is used)")
    p.add_argument("--out", required=True, help="output folder for the adapter and logs")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--max-steps", type=int, default=-1, help="stop after this many optimizer steps (-1 = use epochs)")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--warmup-ratio", type=float, default=0.1)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--grad-checkpointing", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log-every", type=int, default=10)
    return p.parse_args(argv)

# one row per unique (problem, passing solution) in TRL's  prompt-completion format
def build_sft_dataset(pairs_path):
    seen, rows = set(), []
    for pair in read_jsonl(pairs_path, PreferencePair):
        key = (pair.task_id, pair.chosen)
        if key in seen:
            continue  
        seen.add(key)
        if is_chat_formatted(pair.prompt):
            rows.append({"prompt": pair.prompt, "completion": pair.chosen})
        else:
            rows.append({"prompt": [{"role": "user", "content": pair.prompt}], "completion": [{"role": "assistant", "content": pair.chosen}]})
    return Dataset.from_list(rows)

def train(args):
    dataset = build_sft_dataset(args.pairs)
    print(f"{len(dataset)} distinct passing solutions")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    on_gpu = torch.cuda.is_available()
    use_bf16 = on_gpu and torch.cuda.get_device_capability()[0] >= 8
    config = SFTConfig(
        output_dir=args.out,
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        warmup_steps=args.warmup_ratio,  
        lr_scheduler_type="linear",
        max_grad_norm=1.0,
        gradient_checkpointing=args.grad_checkpointing,
        completion_only_loss=True,  
        max_length=1024,            
        bf16=use_bf16,
        use_cpu=not on_gpu and not torch.backends.mps.is_available(),
        seed=args.seed,
        logging_steps=args.log_every,
        logging_first_step=True,
        save_strategy="no",         
        report_to="none",
        model_init_kwargs={"dtype": torch.bfloat16 if use_bf16 else torch.float32},
    )
    lora = LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.0, target_modules=LORA_TARGETS, task_type="CAUSAL_LM")
    trainer = SFTTrainer(model=args.model, args=config, train_dataset=dataset, processing_class=tokenizer, peft_config=lora)
    trainer.train()
    out = Path(args.out)
    trainer.save_model(out)          
    tokenizer.save_pretrained(out)
    (out / "train_args.json").write_text(json.dumps(vars(args), indent=2))
    with open(out / "log.jsonl", "w") as f:
        for row in trainer.state.log_history:
            f.write(json.dumps(row) + "\n")
    print(f"saved adapter to {out}")

if __name__ == "__main__":
    train(parse_args())