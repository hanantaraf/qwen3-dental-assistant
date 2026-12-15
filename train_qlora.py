#!/usr/bin/env python3
"""QLoRA fine-tune: Qwen3-8B -> bilingual dental front-desk assistant.

Run on 1x A100 80GB (Vast.ai). Expected: 1.5-3h, $1.50-$3.00.

    python3 train_qlora.py --data data/train.jsonl --out runs/dental-v1

After training, merge and serve:
    python3 merge_lora.py --base Qwen/Qwen3-8B --adapter runs/dental-v1 --out merged/dental-v1
    vllm serve merged/dental-v1 --port 8000
"""
import argparse
import json

import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

BASE = "Qwen/Qwen3-8B"

SYSTEM_PROMPT = (
    "You are the front-desk assistant of a dental clinic. You help callers with "
    "appointments, insurance, price ranges, and emergencies. You never diagnose, "
    "never give exact prices, and never share personal information. Answer in the "
    "language of the caller."
)


def to_chat(example, tok):
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}] + example["messages"]
    return {"text": tok.apply_chat_template(msgs, tokenize=False)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/train.jsonl")
    ap.add_argument("--out", default="runs/dental-v1")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(BASE)
    ds = load_dataset("json", data_files=args.data, split="train")
    ds = ds.map(lambda ex: to_chat(ex, tok), remove_columns=ds.column_names)
    print(f"train examples: {len(ds)}")

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        BASE, quantization_config=bnb, device_map="auto", torch_dtype=torch.bfloat16
    )

    lora = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules="all-linear",
        task_type="CAUSAL_LM",
    )

    cfg = SFTConfig(
        output_dir=args.out,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        max_length=2048,
        logging_steps=10,
        save_strategy="epoch",
        bf16=True,
        report_to=[],
        dataset_text_field="text",
    )

    trainer = SFTTrainer(model=model, args=cfg, train_dataset=ds, peft_config=lora)
    trainer.train()
    trainer.save_model(args.out)
    tok.save_pretrained(args.out)
    meta = {"base": BASE, "data": args.data, "epochs": args.epochs, "lr": args.lr,
            "lora_r": 16, "lora_alpha": 32, "train_examples": len(ds)}
    with open(f"{args.out}/run_meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    print("saved adapter ->", args.out)


if __name__ == "__main__":
    main()
