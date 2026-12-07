"""Continue v1 REINFORCE training to learn the second answer-position distribution."""
import argparse
import hashlib
import json

import torch

from .model import load_policy
from .train_rl import prefix_logits
from .train_sft import RL, RL_V1, SEED, splits, write_json


def train(args):
    model, tokenizer = load_policy(args.base_dir, RL_V1, args.device)
    _, train_rows, _ = splits()
    first, second = prefix_logits(model, tokenizer, train_rows)
    first_prob = (first + model.answer_start_bias.detach().cpu()).softmax(-1)
    reference = second.log_softmax(-1)
    pieces = [tokenizer.decode([i], clean_up_tokenization_spaces=False) for i in range(first.shape[1])]
    hyphen = tokenizer.encode("-")[0]
    assert [i for i, s in enumerate(pieces) if s == "-" or s.startswith("- ")] == [hyphen]
    # Keep the visible '- ' goal and give training credit only when the second
    # sampled token also begins actual answer content. Every token remains possible.
    good = torch.tensor([s.startswith(" ") and any(c.isalnum() for c in s) for s in pieces])
    bias = torch.nn.Parameter(model.answer_second_bias.detach().cpu().clone())
    optimizer = torch.optim.Adam([bias], lr=args.lr)
    rng = torch.Generator().manual_seed(SEED + 3)
    history = []
    for step in range(args.steps):
        ix = torch.randperm(len(train_rows), generator=rng)[:args.batch_size]
        a1 = torch.multinomial(first_prob[ix], args.rollouts, replacement=True, generator=rng)
        lp = (second[ix] + bias).log_softmax(-1)
        p = lp.detach().exp()
        # Conditional actions after a non-hyphen have identically zero reward.
        # They contribute zero in expectation to this second-position gradient.
        a2 = torch.multinomial(p, args.rollouts, replacement=True, generator=rng)
        rewards = good[a2].float() * (a1 == hyphen).float()
        baseline = (rewards.sum(1, keepdim=True)-rewards)/(args.rollouts-1)
        contribution = (rewards - baseline) * lp.gather(1, a2) * (a1 == hyphen)
        loss_pg = -contribution.mean()
        # Regularize the only second-token contexts on which the update is trained.
        kl = (lp.exp() * (lp-reference[ix])).sum(-1).mean()
        optimizer.zero_grad(set_to_none=True)
        (loss_pg + args.kl * kl).backward()
        optimizer.step()
        if step % 10 == 0 or step+1 == args.steps:
            sample = {"step":step+1, "mean_training_reward":rewards.mean().item(),
                      "mean_conditional_kl_nats":kl.item()}
            history.append(sample)
            print(json.dumps(sample), flush=True)
    with torch.no_grad():
        model.answer_second_bias.copy_(bias)
    model.save_adapter(RL)
    write_json("rl_v2_training.json", {
        "algorithm":"on-policy REINFORCE, leave-one-out prompt baseline, conditional forward-KL regularization",
        "initialize_from":"rl_prefix_v1.safetensors",
        "initial_checkpoint_sha256":hashlib.sha256(RL_V1.read_bytes()).hexdigest(),
        "trainable":"one shared, vocabulary-wide second-position logit bias; all previous weights frozen",
        "trainable_parameters":bias.numel(), "steps":args.steps, "rollouts_per_prompt":args.rollouts,
        "batch_size":args.batch_size, "lr":args.lr, "kl_coefficient":args.kl, "seed":SEED+3,
        "reward":"1 iff the first two sampled tokens begin with literal '- ' and the second token contains a letter or digit; 0 otherwise",
        "evaluation_format":"raw generated text starts with '- ', independently of the lexical-content test",
        "history":history, "checkpoint_sha256":hashlib.sha256(RL.read_bytes()).hexdigest()
    })


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-dir", required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--steps", type=int, default=80)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--rollouts", type=int, default=2048)
    p.add_argument("--lr", type=float, default=0.10)
    p.add_argument("--kl", type=float, default=0.04)
    torch.set_num_threads(4)
    train(p.parse_args())
