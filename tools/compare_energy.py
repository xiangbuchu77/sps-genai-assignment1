"""Compare two EBM checkpoints with the same unfiltered sampling protocol.

Metrics use raw 32x32 RGB tensors, never enlarged PNG grids or their padding.
They diagnose texture/artifacts and sample variation, not semantic fidelity,
FID, likelihood, convergence, or a guarantee against mode collapse.
"""

import argparse
import hashlib
import inspect
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from PIL import Image
import torch
import torch.nn.functional as F
from torchvision.datasets import CIFAR10
from torchvision.utils import make_grid

from app.energy import EnergyModel


DEFINITIONS = {
    "high_frequency_power_ratio": "After subtracting each image/channel spatial mean, fraction of FFT2 power at radial frequency >=0.25 cycles/pixel. Lower can also mean blur.",
    "period2_axis_power_ratio": "Fraction of centered FFT2 power where either axis has absolute frequency exactly 1/2 cycles/pixel; not exclusive proof of a checkerboard artifact.",
    "period4_axis_power_ratio": "Fraction of centered FFT2 power where either axis has absolute frequency exactly 1/4 cycles/pixel.",
    "period8_axis_power_ratio": "Fraction of centered FFT2 power where either axis has absolute frequency exactly 1/8 cycles/pixel.",
    "grid_axis_excess_ratio": "Sum of positive row/column spectral excess at bins for periods 2/4/8 over adjacent bins, divided by total power; heuristic with intersecting-frequency double counts.",
    "low_frequency_pairwise_rms": "Mean pairwise Euclidean distance after 4x4 average pooling to RGB8x8, divided by sqrt(192). Lower may signal lost low-frequency variation; it is not a semantic diversity measure.",
    "mean_within_image_std": "Mean per-image standard deviation over its RGB pixels in [-1,1]. Lower can reflect smoothing or collapse.",
    "saturation_fraction": "Fraction of raw channel values with absolute value >=0.95 in [-1,1].",
    "total_variation": "Mean absolute adjacent vertical difference plus mean absolute adjacent horizontal difference in [-1,1]. Lower can reflect blur.",
}

DISPLAY_METRICS = (
    ("high_frequency_power_ratio", "High-frequency power",
     "Centered FFT power ratio at radial frequency >=0.25 cycles/pixel"),
    ("period2_axis_power_ratio", "Period-2 axis power",
     "Centered FFT power ratio on either Nyquist axis"),
    ("low_frequency_pairwise_rms", "Low-frequency pairwise RMS",
     "Mean pairwise RMS of 4x4 average-pooled RGB features"),
)


def diagnose_images(images):
    images = images.detach().cpu().float()
    if images.ndim != 4 or tuple(images.shape[1:]) != (3, 32, 32) or len(images) < 2:
        raise ValueError("Diagnostics require at least two raw RGB32 images.")
    if not torch.isfinite(images).all() or images.min() < -1 or images.max() > 1:
        raise ValueError("Diagnostics require finite images in [-1,1].")
    centered = images - images.mean(dim=(-2, -1), keepdim=True)
    power = torch.fft.fft2(centered).abs().square()
    frequency = torch.fft.fftfreq(32)
    fy, fx = torch.meshgrid(frequency, frequency, indexing="ij")
    total = power.sum().clamp_min(1e-12)
    hf_mask = fx.square() + fy.square() >= 0.25**2
    values = {"high_frequency_power_ratio": (power[..., hf_mask].sum() / total).item()}
    for period in (2, 4, 8):
        mask = (fx.abs() == 1/period) | (fy.abs() == 1/period)
        values[f"period{period}_axis_power_ratio"] = (power[..., mask].sum() / total).item()
    excess = 0.0
    for index in (4, 8, 16, 24, 28):
        column = power[..., :, index].sum()
        neighbors = (power[..., :, (index-1) % 32].sum() + power[..., :, (index+1) % 32].sum()) / 2
        row = power[..., index, :].sum()
        row_neighbors = (power[..., (index-1) % 32, :].sum() + power[..., (index+1) % 32, :].sum()) / 2
        excess += ((column-neighbors).clamp_min(0) + (row-row_neighbors).clamp_min(0)).item()
    features = F.avg_pool2d(images, 4).flatten(1)
    values.update(grid_axis_excess_ratio=excess / total.item(),
                  low_frequency_pairwise_rms=(torch.pdist(features).mean() / math.sqrt(features.shape[1])).item(),
                  mean_within_image_std=images.flatten(1).std(dim=1).mean().item(),
                  saturation_fraction=(images.abs() >= 0.95).float().mean().item(),
                  total_variation=((images[..., 1:, :] - images[..., :-1, :]).abs().mean()
                                   + (images[..., :, 1:] - images[..., :, :-1]).abs().mean()).item())
    if not all(math.isfinite(value) for value in values.values()):
        raise FloatingPointError("Non-finite artifact diagnostic.")
    return values


def save_grid(images, destination):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    display = (images.detach().cpu() + 1).div(2).clamp(0, 1)
    grid = make_grid(display, nrow=8, padding=2)
    pixels = grid.permute(1, 2, 0).mul(255).round().to(torch.uint8).numpy()
    result = Image.fromarray(pixels)
    result.resize((result.width*4, result.height*4), Image.Resampling.NEAREST).save(destination)


def draw_samples(model, *, count=64, seed=1234, steps=256, sampling_jitter=0):
    if isinstance(sampling_jitter, bool) or not isinstance(sampling_jitter, int) or not 0 <= sampling_jitter <= 4:
        raise ValueError("sampling_jitter must be an integer from 0 to 4.")
    if hasattr(model, "sampling_jitter"):
        original_jitter = model.sampling_jitter
        try:
            model.sampling_jitter = sampling_jitter
            return model.sample(count, steps=steps, seed=seed), "app.energy.EnergyModel.sample"
        finally:
            model.sampling_jitter = original_jitter
    if "sampling_jitter" in inspect.signature(model.sample).parameters:
        return model.sample(count, steps=steps, seed=seed, sampling_jitter=sampling_jitter), "app.energy.EnergyModel.sample"
    if sampling_jitter:
        raise RuntimeError("Production EnergyModel.sample does not support sampling_jitter.")
    return model.sample(count, steps=steps, seed=seed), "app.energy.EnergyModel.sample"


def state_dict_digest(state_dict):
    digest = hashlib.sha256()
    for name, value in sorted(state_dict.items()):
        tensor = value.detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str((str(tensor.dtype), list(tensor.shape))).encode())
        digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def sample_checkpoint(path, *, device, count, seed, steps, step_size, noise_std, sampling_jitter=0):
    path = Path(path).resolve()
    checkpoint_bytes = path.read_bytes()
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = EnergyModel(**checkpoint["model_config"]).to(device).eval()
    model.load_state_dict(checkpoint["model_state_dict"])
    model.step_size, model.noise_std = step_size, noise_std
    before = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    rng = torch.random.get_rng_state().clone()
    images, implementation = draw_samples(model, count=count, steps=steps, seed=seed, sampling_jitter=sampling_jitter)
    images = images.detach().cpu()
    assert all(torch.equal(before[key], value.detach().cpu()) for key, value in model.state_dict().items())
    assert torch.equal(rng, torch.random.get_rng_state())
    assert not model.training and all(parameter.grad is None for parameter in model.parameters())
    assert checkpoint_bytes == path.read_bytes(), "Checkpoint changed during comparison."
    details = {"checkpoint": str(path), "checkpoint_sha256": hashlib.sha256(checkpoint_bytes).hexdigest(),
               "epoch": checkpoint["epoch"], "train_count": checkpoint["train_count"],
               "model_config": checkpoint["model_config"],
               "architecture": getattr(model, "architecture", "strided"),
               "state_dict_digest": state_dict_digest(checkpoint["model_state_dict"]),
               "sampling": {"count": count, "seed": seed, "steps": steps, "filtered": False,
                            "step_size": step_size, "noise_std": noise_std,
                            "sampling_jitter": sampling_jitter, "implementation": implementation},
               "weights_unchanged": True, "evaluation_mode_preserved": True,
               "parameter_gradients_absent": True, "global_cpu_rng_preserved": True}
    return images, details


def compare(*, before_checkpoint, after_checkpoint, output_json, before_grid, after_grid,
            device="cpu", count=64, seed=1234, steps=256, step_size=10.0, noise_std=0.005,
            before_jitter=0, after_jitter=0, before_steps=None, after_steps=None,
            method_description=None):
    if count != 64:
        raise ValueError("The final comparison protocol uses all 64 samples.")
    torch.set_num_threads(2)
    before_steps = steps if before_steps is None else before_steps
    after_steps = steps if after_steps is None else after_steps
    before, before_details = sample_checkpoint(before_checkpoint, device=device, count=count,
                                              seed=seed, steps=before_steps, step_size=step_size, noise_std=noise_std,
                                              sampling_jitter=before_jitter)
    after, after_details = sample_checkpoint(after_checkpoint, device=device, count=count,
                                            seed=seed, steps=after_steps, step_size=step_size, noise_std=noise_std,
                                            sampling_jitter=after_jitter)
    dataset = CIFAR10(ROOT / "data", train=False, download=False)
    real = torch.from_numpy(dataset.data[:count]).permute(0, 3, 1, 2).float().div(127.5).sub(1)
    metrics = [diagnose_images(images) for images in (before, after, real)]
    before_grid, after_grid, output_json = Path(before_grid), Path(after_grid), Path(output_json)
    save_grid(before, before_grid)
    save_grid(after, after_grid)
    before_details.update(grid=str(before_grid.resolve()), grid_sha256=hashlib.sha256(before_grid.read_bytes()).hexdigest())
    after_details.update(grid=str(after_grid.resolve()), grid_sha256=hashlib.sha256(after_grid.read_bytes()).hexdigest())
    same_weights = before_details["state_dict_digest"] == after_details["state_dict_digest"]
    if method_description is None:
        method_description = ("Same trained weights; the sampling controls differ as explicitly recorded."
                              if same_weights else "Different trained checkpoints; architecture and sampling controls are explicitly recorded.")
    observed_changes = (
        f"High-frequency power changed from {metrics[0]['high_frequency_power_ratio']:.4g} "
        f"to {metrics[1]['high_frequency_power_ratio']:.4g}; period-2 axis power changed "
        f"from {metrics[0]['period2_axis_power_ratio']:.4g} to {metrics[1]['period2_axis_power_ratio']:.4g}. "
        f"Low-frequency pairwise RMS changed from {metrics[0]['low_frequency_pairwise_rms']:.4g} "
        f"to {metrics[1]['low_frequency_pairwise_rms']:.4g}."
    )
    remaining_limitations = (
        "Texture statistics do not establish recognizable objects, FID or convergence. "
        "Low-frequency variation does not rule out mode collapse."
    )
    if before_jitter or after_jitter:
        remaining_limitations += " Jitter changes the energy target and uses circular boundaries."
    report = {"status": "passed", "before": before_details, "after": after_details,
              "same_trained_weights": same_weights,
              "original_state_dict_digest": before_details["state_dict_digest"],
              "optimized_state_dict_digest": after_details["state_dict_digest"],
              "method_description": method_description,
              "sampling": {"count": count, "seed": seed, "filtered": False,
                           "step_size": step_size, "noise_std": noise_std,
                           "device": device, "torch_version": str(torch.__version__),
                           "image_shape": [3, 32, 32], "raw_range": [-1, 1]},
              "real_reference": {"dataset": "CIFAR-10", "split": "official test split",
                                 "indices": list(range(count)), "count": count,
                                 "usage": "Consulted during artifact inspection and sampling tuning; not an untouched final test."},
              "metric_rows": [{"name": label, "before": metrics[0][key], "after": metrics[1][key],
                               "real_reference": metrics[2][key], "definition": definition}
                              for key, label, definition in DISPLAY_METRICS],
              "additional_diagnostics": {"before": metrics[0], "after": metrics[1],
                                         "real_reference": metrics[2], "definitions": DEFINITIONS},
              "observed_changes": observed_changes,
              "remaining_limitations": remaining_limitations,
              "interpretation": [
                  "Metrics measure raw32 RGB tensors; PNG padding and nearest-neighbor enlargement are excluded.",
                  "Reduced high-frequency power, grid-band power or adjacent differences can reflect smoothing, not better objects.",
                  "Compare low-frequency sample variation, pixel standard deviation and clipping alongside texture diagnostics.",
                  "These diagnostics do not establish FID, semantic quality, convergence or absence of mode collapse.",
                  "Both checkpoints use the same device, count, seed, step_size and noise_std. Each group's steps and sampling_jitter are explicit in before.sampling/after.sampling; no images are filtered.",
                  "Positive sampling_jitter uses circular spatial shifts, changing the objective toward translation-averaged energy and introducing wrap boundaries; it is not exact sampling from the original unshifted energy."
              ]}
    report["reference"] = report["real_reference"]
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before-checkpoint", type=Path, required=True)
    parser.add_argument("--after-checkpoint", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, default=ROOT / "models/energy_optimization.json")
    parser.add_argument("--before-grid", type=Path, default=ROOT / "examples/cifar10_energy_before.png")
    parser.add_argument("--after-grid", type=Path, default=ROOT / "examples/cifar10_energy.png")
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--steps", type=int, default=256)
    parser.add_argument("--before-jitter", type=int, default=0)
    parser.add_argument("--after-jitter", type=int, default=0)
    parser.add_argument("--before-steps", type=int)
    parser.add_argument("--after-steps", type=int)
    parser.add_argument("--method-description")
    args = parser.parse_args()
    report = compare(before_checkpoint=args.before_checkpoint, after_checkpoint=args.after_checkpoint,
                     output_json=args.output_json, before_grid=args.before_grid, after_grid=args.after_grid,
                     device=args.device, seed=args.seed, steps=args.steps,
                     before_jitter=args.before_jitter, after_jitter=args.after_jitter,
                     before_steps=args.before_steps, after_steps=args.after_steps,
                     method_description=args.method_description)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
