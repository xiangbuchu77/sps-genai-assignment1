"""Record inference-only spatial jitter without changing trained EBM weights.

Run after training and before generating comparison grids/rebuilding Docker.
The checkpoint and its adjacent energy_metrics.json must describe the same run.
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from app.energy import EnergyModel
from train_energy import verify_checkpoint


def configure(checkpoint_path, jitter=2, steps=512):
    checkpoint_path = Path(checkpoint_path)
    metrics_path = checkpoint_path.with_name("energy_metrics.json")
    metrics = json.loads(metrics_path.read_text())
    source_hash = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
    if metrics["checkpoint_sha256"] != source_hash:
        raise ValueError("Checkpoint and training metrics do not match.")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    config = dict(checkpoint["model_config"], sampling_jitter=jitter)
    model = EnergyModel(**config)  # Validate the requested sampling setting.
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    if not 1 <= steps <= 1000:
        raise ValueError("steps must be between 1 and 1000.")
    source_state = {name: value.clone() for name, value in checkpoint["model_state_dict"].items()}
    checkpoint["model_config"] = config
    optimization = {
        "source_checkpoint_sha256": source_hash,
        "unchanged_trained_weights": True,
        "training_sampling_jitter": checkpoint["training_config"].get("sampling_jitter", 0),
        "sampling_jitter": jitter,
        "default_sampling_steps": steps,
        "method": "Independent per-step circular spatial shifts; gradients estimate translation-averaged energy. No output filtering.",
    }
    checkpoint["inference_optimization"] = optimization
    temporary = checkpoint_path.with_suffix(".temporary.pt")
    torch.save(checkpoint, temporary)
    restored = torch.load(temporary, map_location="cpu", weights_only=True)
    if not all(torch.equal(value, restored["model_state_dict"][name]) for name, value in source_state.items()):
        raise AssertionError("Trained parameters changed while recording sampling settings.")
    temporary.replace(checkpoint_path)
    metrics.update(
        model_config=config,
        checkpoint_sha256=hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
        inference_langevin_steps=steps,
        inference_sampling_jitter=jitter,
        inference_optimization=optimization,
        verification=verify_checkpoint(checkpoint_path, steps=steps),
    )
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n")
    return optimization


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "models/cifar10_energy.pt")
    parser.add_argument("--jitter", type=int, default=2)
    parser.add_argument("--steps", type=int, default=512)
    args = parser.parse_args()
    torch.set_num_threads(2)
    print(json.dumps(configure(args.checkpoint, args.jitter, args.steps), indent=2))
