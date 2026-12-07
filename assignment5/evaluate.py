"""Evaluate greedy and sampled answers on the Nectar development or original blind set."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from .model import follows_format, generate_batch, load_policy
from .train_sft import SFT, RL, ROOT, RESULTS, SEED, splits, write_json


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evaluate(args):
    if args.retrained_output:
        provided = args.retrained_output.resolve()
        published = {p.resolve() for p in RESULTS.glob("*.json")}
        if provided in published:
            raise ValueError("Choose a new output file to preserve the published run")
    elif args.sft_adapter != SFT or args.rl_adapter != RL:
        raise ValueError("Use --retrained-output PATH when evaluating custom adapters")
    if args.dataset == "blind":
        freeze = json.loads((RESULTS / "freeze.json").read_text())
        prompt_file = ROOT / "eval_questions.json"
        if digest(prompt_file) != freeze["blind_file_sha256"]:
            raise ValueError("Blind prompt set has changed")
        if not args.retrained_output and (
            digest(args.rl_adapter) != freeze["frozen_rl_sha256"]
            or digest(args.sft_adapter) != freeze["frozen_sft_sha256"]
        ):
            raise ValueError("For fresh adapters, choose --retrained-output PATH")
        questions = json.loads(prompt_file.read_text())
        if len(questions) != 30 or len(set(questions)) != 30:
            raise ValueError("Expected 30 unique blind questions")
        examples = [{"question_number": i+1} for i in range(len(questions))]
    else:
        _, _, rows = splits()
        questions = [r["question"] for r in rows]
        examples = [{"source_index": r["source_index"]} for r in rows]
    report = {"dataset": args.dataset, "n_questions": len(questions), "max_new_tokens": args.max_new_tokens,
              "sample_seed": SEED + 2, "batch_size": args.batch_size,
              "batch_seed": "sample_seed plus first question's zero-based offset",
              "sampling_temperature": 1.0, "decoder_device": args.device,
              "decoding": "full-vocabulary greedy and multinomial, EOS or token budget; raw decoded new tokens",
              "criterion": "output.startswith('- ')", "content_check": "prefix followed somewhere by a letter or digit",
              "summary": {}, "examples": examples}
    for stage, adapter in (("sft", args.sft_adapter), ("rl", args.rl_adapter)):
        policy, tokenizer = load_policy(args.base_dir, adapter, args.device)
        report[stage+"_adapter_sha256"] = digest(adapter)
        for mode in ("greedy", "sample"):
            key = f"{stage}_{mode}"
            for start in range(0, len(questions), args.batch_size):
                answers = generate_batch(
                    policy, tokenizer, questions[start:start+args.batch_size],
                    args.max_new_tokens, sample=mode=="sample", seed=SEED+2+start
                )
                for r, text in zip(examples[start:start+args.batch_size], answers):
                    ok = follows_format(text)
                    r[key] = {"text": text, "format": ok,
                              "format_with_content": ok and any(c.isalnum() for c in text[2:])}
            passes = sum(r[key]["format"] for r in examples)
            report["summary"][key] = {
                "passes": passes, "n": len(examples), "rate": passes/len(examples),
                "format_with_content": sum(r[key]["format_with_content"] for r in examples),
                "unique_answers":len({r[key]["text"] for r in examples})
            }
            print(key, report["summary"][key], flush=True)
        del policy
    if args.retrained_output:
        args.retrained_output.parent.mkdir(parents=True, exist_ok=True)
        args.retrained_output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    else:
        write_json("heldout.json" if args.dataset == "blind" else "development_v2.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-dir", required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--dataset", choices=["development", "blind"], required=True)
    p.add_argument("--sft-adapter", type=Path, default=SFT)
    p.add_argument("--rl-adapter", type=Path, default=RL)
    p.add_argument("--retrained-output", type=Path, help="Write a new result for alternate or freshly retrained weights")
    p.add_argument("--max-new-tokens", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=4)
    torch.set_num_threads(4)
    evaluate(p.parse_args())
