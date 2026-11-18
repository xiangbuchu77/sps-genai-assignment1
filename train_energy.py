"""Train the course-style RGB energy model on the CIFAR-10 training split."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import platform
import random
import time

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, TensorDataset
import torchvision
from torchvision.datasets import CIFAR10
from torchvision.utils import make_grid

from app.energy import EnergyModel, ReplayBuffer, train_step


def save_grid(samples, destination):
    grid = make_grid((samples.detach().cpu() + 1).div(2).clamp(0, 1),
                     nrow=math.ceil(math.sqrt(len(samples))), padding=2)
    pixels = grid.permute(1, 2, 0).mul(255).round().to(torch.uint8).numpy()
    Image.fromarray(pixels).resize((544, 544), resample=Image.Resampling.NEAREST).save(destination)


def verify_checkpoint(checkpoint_path, *, steps=256):
    """Check the portable inference weights independently on CPU."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    restored = EnergyModel(**checkpoint["model_config"])
    restored.load_state_dict(checkpoint["model_state_dict"])
    restored.eval()
    states = {key: value.clone() for key, value in restored.state_dict().items()}
    rng = torch.random.get_rng_state().clone()
    samples = restored.sample(4, steps=steps, seed=1234)
    duplicate = restored.sample(4, steps=steps, seed=1234)
    different = restored.sample(4, steps=steps, seed=4321)
    checks = {"cpu_checkpoint_reload": True,
              "finite_rgb32_samples": samples.shape == (4, 3, 32, 32) and bool(torch.isfinite(samples).all()),
              "sample_range_valid": bool(samples.min() >= -1 and samples.max() <= 1),
              "same_seed_reproducible": torch.equal(samples, duplicate),
              "different_seed_changes_samples": not torch.equal(samples, different),
              "weights_unchanged": all(torch.equal(states[key], value) for key, value in restored.state_dict().items()),
              "evaluation_mode_preserved": not restored.training,
              "parameter_gradients_absent": all(parameter.grad is None for parameter in restored.parameters()),
              "global_cpu_rng_unchanged": torch.equal(rng, torch.random.get_rng_state())}
    if not all(checks.values()):
        raise AssertionError(f"Checkpoint inference verification failed: {checks}")
    return {"status": "passed", "checks": checks, "sample_shape": list(samples.shape),
            "sample_min": samples.min().item(), "sample_max": samples.max().item(), "steps": steps}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("models"))
    parser.add_argument("--example-dir", type=Path, default=Path("examples"))
    parser.add_argument("--preview-dir", type=Path, default=Path("tmp/assignment4/energy_previews"))
    parser.add_argument("--architecture", choices=["strided", "avgpool"], default="avgpool")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--sample-steps", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "mps", "cuda", "cpu"], default="auto")
    parser.add_argument("--max-batches", type=int, help="Explicitly limited benchmark, not a full epoch.")
    parser.add_argument("--resume", action="store_true", help="Resume weights/optimizer/history; RNG/replay restart.")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.steps < 1 or (args.max_batches is not None and args.max_batches < 1):
        parser.error("epochs, batch-size, steps and max-batches must be positive")
    torch.set_num_threads(4)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    device = torch.device(device_name)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    previews = args.preview_dir
    previews.mkdir(parents=True, exist_ok=True)
    examples = args.example_dir
    examples.mkdir(parents=True, exist_ok=True)
    dataset = CIFAR10(args.data_dir, train=True, download=True)
    images = torch.from_numpy(dataset.data).permute(0, 3, 1, 2).contiguous().float().div_(127.5).sub_(1)
    loader = DataLoader(TensorDataset(images), batch_size=args.batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(args.seed), num_workers=0)
    model_config = {"base_channels": 16, "step_size": 10.0, "noise_std": 0.005,
                    "architecture": args.architecture}
    model = EnergyModel(**model_config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, betas=(0.0, 0.999))
    replay = ReplayBuffer(capacity=8192, restart_probability=0.05)
    history = []
    checkpoint_path = args.output_dir / "cifar10_energy.pt"
    if args.resume:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        previous_config = {"architecture": "strided", **checkpoint["model_config"]}
        # Inference-only jitter is reapplied after training, so it must not
        # prevent resuming the same network and optimizer configuration.
        previous_config.pop("sampling_jitter", None)
        if previous_config != model_config:
            raise ValueError("Resume architecture/configuration differs from the checkpoint.")
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        history = json.loads((args.output_dir / "energy_training_history.json").read_text())
    training_config = {"architecture": args.architecture,
                       "batch_size": args.batch_size, "langevin_steps": args.steps,
                       "step_size": 10.0, "noise_std": 0.005, "energy_regularization_alpha": 0.1,
                       "replay_capacity": 8192, "restart_probability": 0.05,
                       "optimizer": "Adam", "learning_rate": 1e-4, "betas": [0.0, 0.999],
                       "gradient_norm_clip": 0.1, "seed": args.seed,
                       "input_normalization": "uint8 / 127.5 - 1",
                       "max_batches": args.max_batches}
    started = time.perf_counter()
    print(f"EBM device={device}, CIFAR-10 train images={len(dataset)}, batch={args.batch_size}, "
          f"Langevin steps={args.steps}, target epochs={args.epochs}, max_batches={args.max_batches}", flush=True)
    for epoch in range(len(history) + 1, args.epochs + 1):
        epoch_started = time.perf_counter()
        sums = {}
        examples_seen = updates = 0
        for batch_index, (real,) in enumerate(loader):
            if args.max_batches is not None and batch_index >= args.max_batches:
                break
            result = train_step(model, real.to(device), optimizer, replay, steps=args.steps, alpha=0.1)
            for key, value in result.items():
                sums[key] = sums.get(key, 0.0) + value * len(real)
            examples_seen += len(real)
            updates += 1
            if updates % 100 == 0:
                print(f"Epoch {epoch}: {updates}/{len(loader)} batches, "
                      f"{time.perf_counter() - epoch_started:.1f}s", flush=True)
        if not examples_seen:
            raise RuntimeError("No training batches.")
        if device.type == "mps":
            torch.mps.synchronize()
        record = {"epoch": epoch, "examples": examples_seen, "updates": updates,
                  **{key: total / examples_seen for key, total in sums.items()},
                  "seconds": time.perf_counter() - epoch_started}
        history.append(record)
        (args.output_dir / "energy_training_history.json").write_text(json.dumps(history, indent=2) + "\n")
        model.eval()
        checkpoint = {"model_type": "energy", "model_config": model_config,
                      "model_state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
                      "optimizer_state_dict": optimizer.state_dict(),
                      "epoch": epoch, "dataset": "CIFAR-10", "train_count": examples_seen,
                      "training_config": training_config}
        torch.save(checkpoint, checkpoint_path)
        print(f"Epoch {epoch}: loss={record['loss']:.5f}, real E={record['real_energy']:.5f}, "
              f"negative E={record['negative_energy']:.5f}, {record['seconds']:.1f}s", flush=True)
        preview = model.sample(16, steps=args.sample_steps, seed=1234)
        save_grid(preview, previews / f"epoch_{epoch:03d}.png")
    samples = model.sample(64, steps=args.sample_steps, seed=1234)
    sample_path = examples / "cifar10_energy.png" if args.max_batches is None else args.output_dir / "energy_benchmark.png"
    save_grid(samples, sample_path)
    model.eval()
    test_set = CIFAR10(args.data_dir, train=False, download=False)
    probe = torch.from_numpy(test_set.data[:1000]).permute(0, 3, 1, 2).float().div_(127.5).sub_(1)
    rng = torch.Generator().manual_seed(5678)
    uniform = torch.rand(probe.shape, generator=rng).mul_(2).sub_(1)
    with torch.inference_mode():
        real_energy = torch.cat([model(batch.to(device)).cpu() for batch in probe.split(128)]).mean().item()
        uniform_energy = torch.cat([model(batch.to(device)).cpu() for batch in uniform.split(128)]).mean().item()
    metrics = {"dataset": "CIFAR-10", "split": "official training split", "available_train_count": len(dataset),
               "full_training": args.max_batches is None,
               "train_count": history[-1]["examples"],
               "examples_processed": sum(record["examples"] for record in history),
               "train_count_per_epoch": history[-1]["examples"], "epochs": history[-1]["epoch"],
               "training_scope": "all official training images" if args.max_batches is None else "limited benchmark",
               "total_optimizer_updates": sum(record["updates"] for record in history),
               "device": str(device), "python": platform.python_version(),
               "torch": str(torch.__version__), "torchvision": str(torchvision.__version__),
               "model_parameters": sum(p.numel() for p in model.parameters()),
               "image_shape": [3, 32, 32], "training_config": training_config,
               "elapsed_seconds": time.perf_counter() - started,
               "final_epoch": history[-1], "preview_seed": 1234, "preview_count": 64,
               "inference_langevin_steps": args.sample_steps,
               "diagnostic_test_count": 1000, "diagnostic_mean_test_energy": real_energy,
               "diagnostic_mean_uniform_noise_energy": uniform_energy,
               "diagnostic_note": "Energy comparison is a training diagnostic, not image quality or likelihood.",
               "quality_note": "All generated samples shown without filtering; no FID, convergence or photorealism claim.",
               "checkpoint_sha256": hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()}
    metrics["verification"] = verify_checkpoint(checkpoint_path, steps=args.sample_steps)
    (args.output_dir / "energy_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
