"""Reproduce Assignment 4 Q1-Q9 numerical and autograd results.

Run: python tools/verify_assignment4_theory.py
Optional: --course-root /path/to/5560_APPLIED_GENERATIVE_AI
"""

import argparse
import importlib.util
import json
import math
import platform
import sys
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True


def sinusoidal_embedding(t, dim=8, max_period=10000.0):
    """Return interleaved [sin(w0*t),cos(w0*t),...] in float64."""
    if dim <= 0 or dim % 2:
        raise ValueError("dim must be positive and even")
    times = torch.as_tensor(t, dtype=torch.float64).reshape(-1, 1)
    frequencies = torch.exp(
        -math.log(max_period) * torch.arange(dim // 2, dtype=torch.float64)
        / (dim // 2)
    )
    angles = times * frequencies
    return torch.stack((angles.sin(), angles.cos()), dim=-1).flatten(1)


def backward_error(loss):
    try:
        loss.backward()
    except RuntimeError as error:
        return str(error)
    raise AssertionError("A RuntimeError was expected")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "models/theory_verification.json")
    parser.add_argument("--course-root", type=Path)
    args = parser.parse_args()
    results = {"python_version": platform.python_version(),
               "pytorch_version": str(torch.__version__), "device": "cpu"}
    torch.manual_seed(6890)
    torch.set_num_threads(2)

    # Q1-Q2: double precision preserves the printed numerical precision.
    embedding = sinusoidal_embedding([1.0])[0]
    expected = torch.tensor([
        0.8414709848078965, 0.5403023058681398,
        0.09983341664682815, 0.9950041652780258,
        0.009999833334166664, 0.9999500004166653,
        0.0009999998333333417, 0.9999995000000417,
    ], dtype=torch.float64)
    torch.testing.assert_close(embedding, expected, rtol=1e-12, atol=1e-12)
    results["q2"] = {
        "frequencies": [1.0, 0.1, 0.01, 0.001],
        "interleaved_sin_cos": embedding.tolist(),
        "concatenated_sin_then_cos": torch.cat(
            (embedding[0::2], embedding[1::2])).tolist(),
    }

    # Q4: an explicit stride-2 convolution with size-halving padding.
    down = nn.Sequential(
        nn.Conv2d(3, 8, kernel_size=3, stride=2, padding=1),
        nn.Conv2d(8, 16, kernel_size=3, stride=2, padding=1),
        nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
    )
    with torch.no_grad():
        bottleneck = down(torch.zeros(1, 3, 64, 64))
    assert list(bottleneck.shape) == [1, 32, 8, 8]
    results["q4"] = {"spatial_resolutions": [64, 32, 16, 8],
                     "verified_bottleneck_shape": list(bottleneck.shape),
                     "convolution": "kernel=3, stride=2, padding=1"}

    # Q5: the course practical uses L1; the submitted DDPM uses MSE.
    true_noise = torch.tensor([-1., 0., 1., 2.]).reshape(1, 1, 2, 2)
    predicted_noise = torch.zeros_like(true_noise)
    loss = nn.functional.mse_loss(predicted_noise, true_noise)
    mae = nn.functional.l1_loss(predicted_noise, true_noise)
    assert loss.item() == 1.5
    assert mae.item() == 1.0
    results["q5"] = {"known_noise_mse": loss.item(), "known_noise_mae": mae.item(),
                     "course_practical_loss": "L1 / mean absolute error",
                     "submitted_implementation_loss": "mean squared error"}

    # Q6: the supplied example and its requires_grad=False variant.
    x = torch.tensor([2.0], requires_grad=True)
    y = x**2 + 3*x
    y.backward()
    assert x.grad.item() == 7.0
    x_false = torch.tensor([2.0], requires_grad=False)
    y_false = x_false**2 + 3*x_false
    false_error = backward_error(y_false)
    results["q6"] = {
        "x_grad": x.grad.tolist(), "requires_grad_false_x_grad": x_false.grad,
        "requires_grad_false_y_requires_grad": y_false.requires_grad,
        "requires_grad_false_backward_error": false_error,
        "torch_tensor_default_requires_grad": torch.tensor([2.0]).requires_grad,
    }

    # Q7: constants versus explicitly trainable weights.
    x = torch.tensor([2.0], requires_grad=True)
    w = torch.tensor([1.0, 3.0])
    (w[0]*x**2 + w[1]*x).backward()
    assert x.grad.item() == 7.0 and w.grad is None
    results["q7"] = {"original_x_grad": x.grad.tolist(),
                     "original_w_grad": w.grad}
    x = torch.tensor([2.0], requires_grad=True)
    w = torch.tensor([1.0, 3.0], requires_grad=True)
    (w[0]*x**2 + w[1]*x).backward()
    torch.testing.assert_close(w.grad, torch.tensor([4., 2.]))
    results["q7"].update({"fixed_x_grad": x.grad.tolist(),
                          "fixed_w_grad": w.grad.tolist()})

    # Q8: detach breaks the graph; clone preserves it.
    x = torch.tensor([1.0], requires_grad=True)
    y = x*3
    z = y.detach()
    w = z*2
    results["q8"] = {"detached_z_requires_grad": z.requires_grad,
                     "original_backward_error": backward_error(w)}
    x = torch.tensor([1.0], requires_grad=True)
    y = x*3
    z = y.clone()
    w = z*2
    w.backward()
    assert x.grad.item() == 6.0
    results["q8"]["fixed_x_grad"] = x.grad.tolist()
    x = torch.tensor([1.0], requires_grad=True)
    z = (x*3).detach().requires_grad_(True)
    (z*2).backward()
    assert x.grad is None and z.grad.item() == 2.0
    results["q8"]["reattached_leaf_x_grad"] = x.grad
    results["q8"]["reattached_leaf_z_grad"] = z.grad.tolist()

    # Q9: separate forward graphs still accumulate in the same leaf's .grad.
    x = torch.tensor([1.0], requires_grad=True)
    (x*2).backward()
    first = x.grad.clone()
    (x*3).backward()
    second = x.grad.clone()
    assert first.item() == 2.0 and second.item() == 5.0
    x.grad = None
    (x*3).backward()
    assert x.grad.item() == 3.0
    results["q9"] = {"first_backward_x_grad": first.tolist(),
                     "second_backward_x_grad": second.tolist(),
                     "after_reset_then_backward_x_grad": x.grad.tolist()}

    # Verify the submitted implementation uses the written embedding convention.
    source = ROOT / "app/diffusion.py"
    spec = importlib.util.spec_from_file_location("assignment4_diffusion", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    actual = module.sinusoidal_embedding(torch.tensor([1]), dimension=8)
    torch.testing.assert_close(actual[0].double(), expected, rtol=1e-6, atol=1e-7)
    model = module.DiffusionModel(base_channels=8).eval()
    assert torch.all(model.alpha_bars > 0) and torch.all(model.alpha_bars < 1)
    assert torch.all(torch.diff(model.alpha_bars) < 0)
    clean = torch.randn(2, 3, 32, 32)
    noise = torch.randn_like(clean)
    timesteps = torch.tensor([0, model.timesteps - 1])
    alpha = model.alpha_bars[timesteps].reshape(-1, 1, 1, 1)
    noisy = model.add_noise(clean, timesteps, noise)
    torch.testing.assert_close(noisy, alpha.sqrt()*clean + (1-alpha).sqrt()*noise)
    recovered = (noisy-(1-alpha).sqrt()*noise)/alpha.sqrt()
    torch.testing.assert_close(recovered, clean, rtol=1e-3, atol=1e-3)
    with torch.no_grad():
        prediction = model(noisy, timesteps)
    assert prediction.shape == (2, 3, 32, 32)
    assert torch.isfinite(prediction).all()
    results["submitted_implementation_check"] = {
        "source": "app/diffusion.py", "q2_embedding_matches": True,
        "schedule_positive_and_strictly_decreasing": True,
        "add_noise_matches_equation": True,
        "exact_noise_recovers_clean_with_float32_tolerance": True,
        "unet_verified_output_shape": list(prediction.shape),
        "unet_parameters_were_random": True,
    }

    if args.course_root is not None:
        # Import the course module without importing the helper_lib package.
        source = args.course_root / "helper_lib" / "diffusion.py"
        spec = importlib.util.spec_from_file_location("course_diffusion", source)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        course_embed = module.SinusoidalEmbedding(num_frequencies=4)
        net = module.UNet(image_size=64, num_channels=3).eval()
        with torch.no_grad():
            prediction = net(torch.zeros(1, 3, 64, 64),
                             torch.ones(1, 1, 1, 1)*0.5)
        assert prediction.shape == (1, 3, 64, 64)
        assert torch.isfinite(prediction).all()
        results["course_source_check"] = {
            "source": str(source),
            "embedding_frequencies_for_4_pairs":
                (course_embed.angular_speeds.flatten()/(2*math.pi)).tolist(),
            "embedding_layout": "all sine components, then all cosine components",
            "embedding_scalar": "noise variance, not integer timestep",
            "unet_verified_output_shape": list(prediction.shape),
            "unet_output_is_finite": True,
            "unet_parameters_were_random": True,
        }

    results["all_checks_passed"] = True
    Path(args.output).write_text(json.dumps(results, indent=2)+"\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
