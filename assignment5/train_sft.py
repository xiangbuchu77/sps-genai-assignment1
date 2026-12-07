"""Rebuild the Module 9 question-answer checkpoint using rank-1 Nectar answers."""
import argparse
import hashlib
import json
import random
from pathlib import Path

import torch
from torch.nn import functional as F
from .model import load_policy, prompt_ids

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "nectar.jsonl"
SFT = ROOT / "checkpoints" / "sft.safetensors"
RL = ROOT / "checkpoints" / "rl.safetensors"
RL_V1 = ROOT / "checkpoints" / "rl_prefix_v1.safetensors"
RESULTS = ROOT / "results"
SEED = 5560


def splits():
    rows = [json.loads(line) for line in DATA.read_text().splitlines() if line]
    random.Random(SEED).shuffle(rows)
    if len(rows) < 100 or len({r["question"] for r in rows}) != len(rows):
        raise ValueError("Expected at least 100 distinct questions")
    return rows[:-40], rows[-40:-20], rows[-20:]


def write_json(file, data):
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / file).write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def train(args):
    torch.manual_seed(SEED)
    model, tokenizer = load_policy(args.base_dir, None, args.device)
    model.answer_start_bias.requires_grad_(False)
    model.answer_second_bias.requires_grad_(False)
    # Dropout stays disabled. Only the four LoRA pairs accumulate gradients.
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=args.lr, weight_decay=0.01)
    rows, rl_rows, test_rows = splits()
    examples = []
    for row in rows:
        prefix = prompt_ids(tokenizer, row["question"])
        completion = tokenizer.encode(" " + row["answer"].strip())[:args.answer_tokens]
        if args.answer_tokens >= len(tokenizer.encode(" " + row["answer"].strip())):
            completion += [tokenizer.eos_token_id]
        examples.append((prefix + completion, [-100] * len(prefix) + completion))
    rng = random.Random(SEED)
    epoch_loss = []
    for epoch in range(args.epochs):
        rng.shuffle(examples)
        total_nll = 0.0
        total_tokens = 0
        for start in range(0, len(examples), args.batch_size):
            batch = examples[start:start+args.batch_size]
            width = max(len(ids) for ids, _ in batch)
            ids = torch.tensor([a + [tokenizer.eos_token_id] * (width-len(a)) for a, _ in batch], device=args.device)
            targets = torch.tensor([a + [-100] * (width-len(a)) for _, a in batch], device=args.device)
            optimizer.zero_grad(set_to_none=True)
            logits = model.network(ids, use_cache=False).logits
            loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), targets[:, 1:].reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.)
            optimizer.step()
            count = (targets[:, 1:] != -100).sum().item()
            total_tokens += count
            total_nll += loss.item() * count
        epoch_loss.append(total_nll/total_tokens)
        print(f"SFT epoch {epoch+1} token NLL {epoch_loss[-1]:.4f}", flush=True)
    model.save_adapter(SFT)
    write_json("sft_training.json", {
        "base": "openai-community/gpt2", "revision": "607a30d783dfa663caf39e06633721c8d4cfcd7e",
        "dataset": "berkeley-nest/Nectar", "data_sha256": hashlib.sha256(DATA.read_bytes()).hexdigest(),
        "sft_source_indices": [r["source_index"] for r in rows],
        "rl_source_indices": [r["source_index"] for r in rl_rows],
        "development_source_indices": [r["source_index"] for r in test_rows],
        "epochs": args.epochs, "lr": args.lr, "batch_size": args.batch_size, "seed": SEED,
        "max_answer_tokens": args.answer_tokens, "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "epoch_mean_answer_token_nll": epoch_loss, "device": args.device
    })


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-dir", required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=0.0007)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--answer-tokens", type=int, default=64)
    train(p.parse_args())
