"""A GPT-2 QA policy with attention LoRA and a learned answer-start bias."""
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch import nn
from transformers import AutoTokenizer, GPT2LMHeadModel

RANK = 8
BLOCKS = 4
MAX_QUESTION_TOKENS = 180


class LoRAAttentionProjection(nn.Module):
    def __init__(self, projection):
        super().__init__()
        self.projection = projection
        in_features, out_features = projection.weight.shape
        self.down = nn.Linear(in_features, RANK, bias=False)
        self.up = nn.Linear(RANK, out_features, bias=False)
        nn.init.normal_(self.down.weight, std=0.02)
        nn.init.zeros_(self.up.weight)

    def forward(self, hidden):
        return self.projection(hidden) + self.up(self.down(hidden)) * 2.0


class QAPolicy(nn.Module):
    def __init__(self, base_dir):
        super().__init__()
        self.network = GPT2LMHeadModel.from_pretrained(
            str(base_dir), local_files_only=True, attn_implementation="eager"
        )
        self.network.requires_grad_(False)
        for block in self.network.transformer.h[-BLOCKS:]:
            block.attn.c_attn = LoRAAttentionProjection(block.attn.c_attn)
        self.answer_start_bias = nn.Parameter(torch.zeros(self.network.config.vocab_size))
        self.answer_second_bias = nn.Parameter(torch.zeros(self.network.config.vocab_size))

    def adapter_state(self):
        return {name: p for name, p in self.named_parameters()
                if name in {"answer_start_bias", "answer_second_bias"} or
                name.endswith((".up.weight", ".down.weight"))}

    def save_adapter(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        state = {k: v.detach().cpu().contiguous() for k, v in self.adapter_state().items()}
        # Keep the original one-position checkpoint layout when position two is neutral.
        if not state["answer_second_bias"].count_nonzero().item():
            del state["answer_second_bias"]
        save_file(state, str(path))


def load_policy(base_dir, adapter_path, device="cpu"):
    """Load local GPT-2 plus the self-contained SFT or RL adapter."""
    model = QAPolicy(base_dir)
    tokenizer = AutoTokenizer.from_pretrained(str(base_dir), local_files_only=True)
    if adapter_path is not None:
        state = load_file(str(adapter_path))
        params = model.adapter_state()
        if "answer_second_bias" not in state:
            # The Module 9 and first-position-only checkpoints have no second-position update.
            state["answer_second_bias"] = torch.zeros_like(model.answer_second_bias)
        if params.keys() != state.keys():
            raise ValueError("Adapter does not match the expected GPT-2 QA parameter set")
        with torch.no_grad():
            for name, tensor in state.items():
                params[name].copy_(tensor)
    return model.to(device).eval(), tokenizer


def prompt_ids(tokenizer, question):
    question_ids = tokenizer.encode(" " + question.strip(), add_special_tokens=False)[:MAX_QUESTION_TOKENS]
    return tokenizer.encode("Question:") + question_ids + tokenizer.encode("\nAnswer:")


def prompt_batch(tokenizer, questions, device):
    items = [prompt_ids(tokenizer, q) for q in questions]
    width = max(map(len, items))
    ids = torch.tensor([[tokenizer.eos_token_id] * (width-len(item)) + item for item in items], device=device)
    mask = torch.tensor([[0] * (width-len(item)) + [1] * len(item) for item in items], device=device)
    return ids, mask


@torch.inference_mode()
def generate_batch(model, tokenizer, questions, max_new_tokens=40, *, sample=False, seed=42):
    """Return only decoded new tokens. Greedy is the service default."""
    if max_new_tokens < 1 or max_new_tokens > 128:
        raise ValueError("max_new_tokens must be between 1 and 128")
    device = model.answer_start_bias.device
    ids, mask = prompt_batch(tokenizer, questions, device)
    pos = (mask.cumsum(-1) - 1).clamp_min(0)
    rng = torch.Generator(device="cpu").manual_seed(seed)
    finished = torch.zeros(len(questions), dtype=torch.bool, device=device)
    cache = None
    output = []
    for step in range(max_new_tokens):
        result = model.network(ids, attention_mask=mask, position_ids=pos,
                               past_key_values=cache, use_cache=True)
        logits = result.logits[:, -1]
        if step == 0:
            logits = logits + model.answer_start_bias
        elif step == 1:
            logits = logits + model.answer_second_bias
        if sample:
            token = torch.multinomial(logits.float().softmax(-1).cpu(), 1, generator=rng).squeeze(1).to(device)
        else:
            token = logits.argmax(dim=-1)
        token = torch.where(finished, tokenizer.eos_token_id, token)
        output.append(token.cpu())
        finished = finished | (token == tokenizer.eos_token_id)
        if finished.all().item():
            break
        cache = result.past_key_values
        ids = token[:, None]
        pos = pos[:, -1:] + 1
        mask = torch.cat([mask, torch.ones_like(ids)], dim=-1)
    return [tokenizer.decode(row.tolist(), skip_special_tokens=True, clean_up_tokenization_spaces=False)
            for row in torch.stack(output, dim=1)]


def answer(model, tokenizer, question, max_new_tokens=40):
    return generate_batch(model, tokenizer, [question], max_new_tokens)[0]


def follows_format(text):
    return text.startswith("- ")
