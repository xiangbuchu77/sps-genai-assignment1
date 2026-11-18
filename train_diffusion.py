"""Train the Assignment 4 diffusion U-Net on the full CIFAR-10 training split."""

import argparse
import copy
import hashlib
import json
import platform
import random
import time
from pathlib import Path

import numpy as np
import torch
import torchvision
from PIL import Image
from torch.utils.data import DataLoader, TensorDataset
from torchvision.datasets import CIFAR10
from torchvision.utils import make_grid

from app.diffusion import DiffusionModel


def save_grid(images, path):
    pixels = make_grid((images.detach().cpu()+1).div(2).clamp(0, 1), nrow=8, padding=2)
    pixels = pixels.mul(255).round().byte().permute(1, 2, 0).numpy()
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(pixels).save(path)


@torch.inference_mode()
def evaluation_loss(model, images, seed=907):
    rng = torch.Generator().manual_seed(seed)
    noise = torch.randn(images.shape, generator=rng)
    timesteps = torch.randint(model.timesteps, (len(images),), generator=rng)
    device = next(model.parameters()).device
    model.eval()
    total = 0.0
    for start in range(0, len(images), 128):
        clean = images[start:start+128].to(device)
        eps = noise[start:start+128].to(device)
        t = timesteps[start:start+128].to(device)
        loss = torch.nn.functional.mse_loss(model(model.add_noise(clean, t, eps), t), eps)
        total += loss.item() * len(clean)
    return total / len(images)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("models"))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--timesteps", type=int, default=200)
    parser.add_argument("--learning-rate", type=float, default=0.0002)
    parser.add_argument("--ema-decay", type=float, default=0.995)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    parser.add_argument("--max-batches", type=int, help="Diagnostic limit; not a full training run.")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or (args.max_batches is not None and args.max_batches < 1):
        parser.error("epochs, batch-size and max-batches must be positive")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    device = torch.device(device_name)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    preview_dir = Path("tmp/assignment4/diffusion_previews")
    dataset = CIFAR10(args.data_dir, train=True, download=True)
    images = torch.from_numpy(dataset.data.copy()).permute(0, 3, 1, 2).float().div_(127.5).sub_(1).contiguous()
    loader = DataLoader(TensorDataset(images), batch_size=args.batch_size, shuffle=True, num_workers=0,
                        generator=torch.Generator().manual_seed(args.seed))
    config = {"image_size": 32, "base_channels": args.base_channels, "embedding_dim": 32, "timesteps": args.timesteps}
    model = DiffusionModel(**config).to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.0001)
    training_config = {"epochs": args.epochs, "batch_size": args.batch_size, "learning_rate": args.learning_rate,
                       "optimizer": "AdamW", "weight_decay": 0.0001, "ema_decay": args.ema_decay,
                       "seed": args.seed, "loss": "noise prediction MSE", "schedule": "cosine, s=0.008",
                       "augmentation": "random horizontal flip", "max_batches": args.max_batches}
    history = []
    started = time.perf_counter()
    print(f"Device {device}; CIFAR-10 train={len(images)}; parameters={sum(p.numel() for p in model.parameters())}", flush=True)
    for epoch in range(1, args.epochs + 1):
        epoch_started = time.perf_counter()
        model.train()
        total = updates = 0
        sum_loss = 0.0
        for index, (clean,) in enumerate(loader):
            if args.max_batches is not None and index >= args.max_batches:
                break
            clean = clean.to(device)
            flip = torch.rand((len(clean), 1, 1, 1), device=device) < 0.5
            clean = torch.where(flip, clean.flip(-1), clean)
            noise = torch.randn_like(clean)
            t = torch.randint(args.timesteps, (len(clean),), device=device)
            optimizer.zero_grad(set_to_none=True)
            prediction = model(model.add_noise(clean, t, noise), t)
            loss = torch.nn.functional.mse_loss(prediction, noise)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite diffusion loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            with torch.no_grad():
                for parameter, average in zip(model.parameters(), ema.parameters()):
                    average.lerp_(parameter, 1-args.ema_decay)
            total += len(clean)
            updates += 1
            sum_loss += loss.item() * len(clean)
            if updates % 100 == 0:
                print(f"Epoch {epoch} batch {updates}/{len(loader)} mean MSE={sum_loss/total:.5f}", flush=True)
        record = {"epoch": epoch, "examples": total, "updates": updates, "noise_mse": sum_loss/total,
                  "seconds": time.perf_counter()-epoch_started}
        history.append(record)
        checkpoint = {"model_type": "diffusion", "model_config": config,
                      "model_state_dict": {k: v.detach().cpu() for k,v in ema.state_dict().items()},
                      "epoch": epoch, "dataset": "CIFAR-10", "train_count": total,
                      "available_train_count": len(images),
                      "image_shape": [3,32,32], "weights": "EMA", "training_config": training_config}
        torch.save(checkpoint, args.output_dir / "cifar10_diffusion.pt")
        (args.output_dir / "diffusion_training_history.json").write_text(json.dumps(history, indent=2)+"\n")
        print(json.dumps(record), flush=True)
        if args.max_batches is None and (epoch == 1 or epoch % 5 == 0 or epoch == args.epochs):
            save_grid(ema.sample(64, min(50,args.timesteps), 1234), preview_dir / f"epoch_{epoch:03d}.png")
    sampling_steps = min(50,args.timesteps)
    sample = ema.sample(64, sampling_steps, 1234)
    sample_path = Path("examples/cifar10_diffusion.png") if args.max_batches is None else args.output_dir / "diagnostic_samples.png"
    save_grid(sample, sample_path)
    # Final evaluation only. These held-out images are never optimized on or used
    # to select a checkpoint; the fixed final epoch is the submitted checkpoint.
    test = CIFAR10(args.data_dir, train=False, download=False)
    heldout = torch.from_numpy(test.data[:1000].copy()).permute(0,3,1,2).float().div_(127.5).sub_(1).contiguous()
    baseline = DiffusionModel(**config).to(device)
    metrics = {"dataset": "CIFAR-10", "split": "official training split", "train_count": history[-1]["examples"],
               "available_train_count": len(images),
               "epochs": args.epochs, "full_training": args.max_batches is None,
               "examples_processed": sum(r["examples"] for r in history),
               "optimizer_steps": sum(r["updates"] for r in history),
               "parameter_count": sum(p.numel() for p in model.parameters()),
               "model_config": config, "training_config": training_config, "device": str(device),
               "python": platform.python_version(), "torch": str(torch.__version__),
               "torchvision": str(torchvision.__version__), "final_epoch": history[-1],
               "evaluation": {"split": "first 1000 official test images, no checkpoint selection",
                              "fixed_noise_seed": 907, "untrained_noise_mse": evaluation_loss(baseline, heldout),
                              "trained_ema_noise_mse": evaluation_loss(ema, heldout)},
               "sampling": {"method": "DDIM eta=0", "steps": sampling_steps, "seed": 1234, "count": 64,
                            "filtered": False, "image_shape": [3,32,32]},
               "elapsed_seconds": time.perf_counter()-started,
               "checkpoint_sha256": hashlib.sha256((args.output_dir/"cifar10_diffusion.pt").read_bytes()).hexdigest(),
               "limitations": "Small educational model. No FID/IS or semantic image-quality guarantee is claimed."}
    (args.output_dir/"diffusion_metrics.json").write_text(json.dumps(metrics, indent=2)+"\n")
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
