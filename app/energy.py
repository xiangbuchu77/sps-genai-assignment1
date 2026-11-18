"""RGB CIFAR-10 energy model and replay-buffer Langevin training.

Adapted from Module_7_Practical_1_EnergyBasedMethods.ipynb for RGB input.
The optimized variant separates learned convolutions from average-pooling
downsampling to reduce periodic input-gradient artifacts. The original
strided variant remains loadable. Lower energy denotes a more plausible image.
"""

import threading

import torch
from torch import nn


def _noise(shape, device, dtype, generator=None):
    # A CPU RNG is portable to MPS as well as CPU and is local to each request.
    if generator is None:
        return torch.randn(shape, device=device, dtype=dtype)
    return torch.randn(shape, generator=generator, dtype=dtype).to(device)


class EnergyModel(nn.Module):
    def __init__(self, base_channels=16, step_size=10.0, noise_std=0.005,
                 architecture="strided", sampling_jitter=0):
        super().__init__()
        if not isinstance(base_channels, int) or base_channels < 1:
            raise ValueError("base_channels must be a positive integer.")
        if step_size <= 0 or noise_std < 0:
            raise ValueError("step_size must be positive and noise_std nonnegative.")
        if architecture not in {"strided", "avgpool"}:
            raise ValueError("architecture must be strided or avgpool.")
        if (isinstance(sampling_jitter, bool) or not isinstance(sampling_jitter, int)
                or not 0 <= sampling_jitter <= 4):
            raise ValueError("sampling_jitter must be an integer from 0 to 4.")
        c = base_channels
        layers = []
        for cin, cout, kernel in ((3, c, 5), (c, 2*c, 3),
                                  (2*c, 4*c, 3), (4*c, 4*c, 3)):
            layers.extend((nn.Conv2d(cin, cout, kernel,
                                     1 if architecture == "avgpool" else 2,
                                     kernel//2), nn.SiLU()))
            if architecture == "avgpool":
                # Learn nonlinear features at full resolution before averaging;
                # averaging raw RGB first would hide high-frequency noise.
                layers.append(nn.AvgPool2d(2))
        layers.extend((nn.Flatten(), nn.Linear(4*c*2*2, 4*c), nn.SiLU(),
                       nn.Linear(4*c, 1)))
        self.layers = nn.Sequential(*layers)
        self.architecture = architecture
        self.sampling_jitter = sampling_jitter
        self.step_size = float(step_size)
        self.noise_std = float(noise_std)
        self._sampling_lock = threading.RLock()

    def forward(self, images):
        if images.ndim != 4 or tuple(images.shape[1:]) != (3, 32, 32):
            raise ValueError("EnergyModel expects [B,3,32,32] images.")
        return self.layers(images)

    def langevin(self, initial, *, steps=60, generator=None):
        """Descend image energy while adding small Gaussian perturbations.

        Parameter values, existing parameter gradients, requires_grad flags,
        and module train/eval modes are preserved. The sampler also works
        under an enclosing no_grad/inference_mode context.
        """
        if isinstance(steps, bool) or not isinstance(steps, int) or not 1 <= steps <= 1000:
            raise ValueError("steps must be an integer from 1 to 1000.")
        if initial.ndim != 4 or tuple(initial.shape[1:]) != (3, 32, 32) or not len(initial):
            raise ValueError("Initial images must have nonempty shape [B,3,32,32].")
        if not torch.isfinite(initial).all():
            raise ValueError("Initial images must be finite.")
        parameters = list(self.parameters())
        device = parameters[0].device
        # Keep perturbation draws identical in jitter/no-jitter comparisons.
        jitter_generator = (torch.Generator(device="cpu").manual_seed(generator.initial_seed() + 999)
                            if generator is not None and self.sampling_jitter else None)
        with self._sampling_lock, torch.inference_mode(False), torch.enable_grad():
            flags = [parameter.requires_grad for parameter in parameters]
            modes = [(module, module.training) for module in self.modules()]
            try:
                self.eval()
                self.requires_grad_(False)
                images = initial.detach().to(device=device, dtype=torch.float32).clone().clamp_(-1, 1)
                for _ in range(steps):
                    with torch.no_grad():
                        images = (images + self.noise_std * _noise(
                            images.shape, images.device, images.dtype, generator)).clamp_(-1, 1)
                    images.requires_grad_(True)
                    # Random offsets reduce phase-locked convolution gradients.
                    # This is a stochastic estimate for a translation-averaged
                    # energy, not exact sampling from the unshifted energy.
                    # Circular boundaries are explicit (torch.roll), and the
                    # returned image is never filtered or shifted after sampling.
                    if self.sampling_jitter:
                        offsets = torch.randint(-self.sampling_jitter, self.sampling_jitter + 1,
                                                (2,), generator=jitter_generator).tolist()
                        energy = self(torch.roll(images, tuple(offsets), dims=(-2, -1)))
                    else:
                        energy = self(images)
                    gradients, = torch.autograd.grad(energy.sum(), images)
                    if not torch.isfinite(energy).all() or not torch.isfinite(gradients).all():
                        raise FloatingPointError("Non-finite energy or Langevin gradient.")
                    with torch.no_grad():
                        images = (images - self.step_size * gradients.clamp(-0.03, 0.03)).clamp_(-1, 1)
                return images.detach()
            finally:
                for parameter, flag in zip(parameters, flags):
                    parameter.requires_grad_(flag)
                for module, training in modes:
                    module.training = training

    def sample(self, num_samples=16, steps=512, seed=42):
        if isinstance(num_samples, bool) or not isinstance(num_samples, int) or not 1 <= num_samples <= 64:
            raise ValueError("num_samples must be an integer from 1 to 64.")
        if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed <= 2**32 - 1:
            raise ValueError("seed must be an integer from 0 to 4294967295.")
        generator = torch.Generator(device="cpu").manual_seed(seed)
        with torch.inference_mode(False):
            initial = torch.rand(num_samples, 3, 32, 32, generator=generator).mul_(2).sub_(1)
        return self.langevin(initial, steps=steps, generator=generator)


class ReplayBuffer:
    """Persistent negative chains, with 5% uniform-noise restarts per batch."""

    def __init__(self, capacity=8192, restart_probability=0.05):
        if capacity < 1 or not 0 <= restart_probability <= 1:
            raise ValueError("Invalid replay buffer settings.")
        self.capacity = capacity
        self.restart_probability = restart_probability
        self.images = None

    def sample(self, model, batch_size, steps):
        device = next(model.parameters()).device
        initial = torch.rand(batch_size, 3, 32, 32, device=device).mul_(2).sub_(1)
        if self.images is not None:
            indices = torch.randint(len(self.images), (batch_size,), device=device)
            restart = torch.rand(batch_size, 1, 1, 1, device=device) < self.restart_probability
            initial = torch.where(restart, initial, self.images[indices])
        negatives = model.langevin(initial, steps=steps)
        if self.images is None:
            self.images = negatives.detach()[:self.capacity].clone()
        else:
            self.images = torch.cat((negatives.detach(), self.images), dim=0)[:self.capacity]
        return negatives


def train_step(model, real_images, optimizer, replay, *, steps=60, alpha=0.1):
    if real_images.ndim != 4 or tuple(real_images.shape[1:]) != (3, 32, 32) or not len(real_images):
        raise ValueError("Training images must have nonempty shape [B,3,32,32].")
    if not torch.isfinite(real_images).all() or real_images.min() < -1 or real_images.max() > 1:
        raise ValueError("Training images must be finite and in [-1,1].")
    if alpha < 0:
        raise ValueError("alpha must be nonnegative.")
    model.train()
    real = (real_images + torch.randn_like(real_images) * model.noise_std).clamp(-1, 1)
    negatives = replay.sample(model, len(real), steps)
    optimizer.zero_grad(set_to_none=True)
    scores = model(torch.cat((real, negatives), dim=0))
    real_energy, fake_energy = scores[:len(real)], scores[len(real):]
    contrastive = real_energy.mean() - fake_energy.mean()
    regularization = alpha * (real_energy.square().mean() + fake_energy.square().mean())
    loss = contrastive + regularization
    if not torch.isfinite(loss):
        raise FloatingPointError("Non-finite EBM training loss.")
    loss.backward()
    gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1, error_if_nonfinite=True)
    optimizer.step()
    return {"loss": loss.item(), "contrastive_loss": contrastive.item(),
            "regularization_loss": regularization.item(),
            "real_energy": real_energy.detach().mean().item(),
            "negative_energy": fake_energy.detach().mean().item(),
            "gradient_norm_before_clip": gradient_norm.item()}
