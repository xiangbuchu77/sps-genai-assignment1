"""Fit the QA policy to an exact leading "- " using on-policy REINFORCE."""
import argparse
import json

import torch

from .model import load_policy, prompt_ids
from .train_sft import RL_V1, SFT, SEED, splits, write_json


@torch.inference_mode()
def prefix_logits(model, tokenizer, rows):
    first, after_hyphen = [], []
    hyphen = tokenizer.encode("-")
    assert len(hyphen) == 1
    for row in rows:
        ids = prompt_ids(tokenizer, row["question"]) + hyphen
        ids = torch.tensor([ids], device=model.answer_start_bias.device)
        logits = model.network(ids, use_cache=False).logits[0, -2:].float().cpu()
        first.append(logits[0])
        after_hyphen.append(logits[1])
    return torch.stack(first), torch.stack(after_hyphen)


def train(args):
    torch.manual_seed(SEED)
    model, tokenizer = load_policy(args.base_dir, SFT, args.device)
    _, rows, _ = splits()
    first, second = prefix_logits(model, tokenizer, rows)
    pieces = [tokenizer.decode([i], clean_up_tokenization_spaces=False) for i in range(first.shape[1])]
    hyphen = tokenizer.encode("-")[0]
    # With this tokenizer, a literal '-' is the only possible first token
    # on a successful trajectory; whether it earns reward depends on token 2.
    assert [i for i, s in enumerate(pieces) if s == "-" or s.startswith("- ")] == [hyphen]
    space = torch.tensor([s.startswith(" ") for s in pieces])
    # The conditional policy for all actions after the first is frozen.
    # Cache its probability table so sampling repeated trajectories is cheap.
    second_p = second.softmax(-1)
    reference = first.log_softmax(-1)
    bias = torch.nn.Parameter(torch.zeros(first.size(1)))
    optimizer = torch.optim.Adam([bias], lr=args.lr)
    rng = torch.Generator().manual_seed(SEED + 1)
    log = []
    for step in range(args.steps):
        indices = torch.randperm(len(rows), generator=rng)[:args.batch_size]
        lp = (first[indices] + bias).log_softmax(-1)
        prob = lp.detach().exp()
        a1 = torch.multinomial(prob, args.rollouts, replacement=True, generator=rng)
        # Any other first token irrevocably fails the prefix test. Sample a
        # second token from the actual SFT conditional only on live trajectories.
        hits = (a1 == hyphen)
        rewards = torch.zeros_like(a1, dtype=torch.float)
        for i, idx in enumerate(indices):
            n = hits[i].sum().item()
            if n:
                a2 = torch.multinomial(second_p[idx], n, replacement=True, generator=rng)
                rewards[i, hits[i]] = space[a2].float()
        # Leave-one-out per-question baseline is independent of each action.
        baseline = (rewards.sum(1, keepdim=True) - rewards) / (args.rollouts - 1)
        loss_pg = -((rewards - baseline) * lp.gather(1, a1)).mean()
        kl = (lp.exp() * (lp - reference[indices])).sum(-1).mean()
        loss = loss_pg + args.kl * kl
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % 10 == 0 or step + 1 == args.steps:
            record = {"step": step+1, "mean_sampled_reward": rewards.mean().item(),
                      "mean_hyphen_probability": prob[:, hyphen].mean().item(),
                      "mean_kl_nats": kl.item()}
            log.append(record)
            print(json.dumps(record), flush=True)
    with torch.no_grad():
        model.answer_start_bias.copy_(bias)
    model.save_adapter(RL_V1)
    write_json("rl_v1_training.json", {
        "algorithm": "on-policy Monte Carlo REINFORCE with a leave-one-out prompt baseline and forward KL to SFT",
        "reward": "1 iff decoded answer starts with a hyphen and ASCII space; 0 otherwise",
        "steps": args.steps, "seed": SEED + 1, "lr": args.lr, "kl_coefficient": args.kl,
        "batch_size": args.batch_size, "rollouts_per_prompt": args.rollouts,
        "trainable_parameters": bias.numel(), "training_prompts": len(rows),
        "history": log
    })


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-dir", required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--steps", type=int, default=130)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--rollouts", type=int, default=4096)
    p.add_argument("--lr", type=float, default=0.18)
    p.add_argument("--kl", type=float, default=0.006)
    torch.set_num_threads(4)
    train(p.parse_args())
