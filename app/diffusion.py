"""A small time-conditioned RGB U-Net and cosine-schedule diffusion model.

Training predicts standard Gaussian noise with MSE. Sampling uses deterministic
DDIM (eta=0) from request-local Gaussian noise. Images use the range [-1, 1].
"""

import math

import torch
from torch import nn
from torch.nn import functional as F


def sinusoidal_embedding(timesteps, dimension=32, max_period=10000):
    """Interleaved sin/cos pairs with frequency max_period**(-2*j/d)."""
    if dimension < 2 or dimension % 2:
        raise ValueError("Embedding dimension must be positive and even.")
    frequencies = torch.exp(
        -math.log(max_period) * torch.arange(dimension // 2, device=timesteps.device)
        / (dimension // 2)
    )
    angles = timesteps.float().reshape(-1, 1) * frequencies
    return torch.stack((angles.sin(), angles.cos()), dim=-1).flatten(1)


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, time_dim):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.time = nn.Linear(time_dim, out_channels)
        self.norm2 = nn.GroupNorm(8, out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.skip = nn.Identity() if in_channels == out_channels else nn.Conv2d(in_channels, out_channels, 1)

    def forward(self, images, time_embedding):
        hidden = self.conv1(F.silu(self.norm1(images)))
        hidden = hidden + self.time(F.silu(time_embedding))[:, :, None, None]
        hidden = self.conv2(F.silu(self.norm2(hidden)))
        return (hidden + self.skip(images)) / math.sqrt(2)


class NoiseUNet(nn.Module):
    def __init__(self, base_channels=32, embedding_dim=32):
        super().__init__()
        c = base_channels
        time_dim = c * 4
        self.embedding_dim = embedding_dim
        self.time_mlp = nn.Sequential(nn.Linear(embedding_dim, time_dim), nn.SiLU(), nn.Linear(time_dim, time_dim))
        self.input = nn.Conv2d(3, c, 3, padding=1)
        self.down1 = ResidualBlock(c, c, time_dim)
        self.pool1 = nn.Conv2d(c, 2*c, 4, 2, 1)
        self.down2 = ResidualBlock(2*c, 2*c, time_dim)
        self.pool2 = nn.Conv2d(2*c, 3*c, 4, 2, 1)
        self.down3 = ResidualBlock(3*c, 3*c, time_dim)
        self.pool3 = nn.Conv2d(3*c, 4*c, 4, 2, 1)
        self.mid1 = ResidualBlock(4*c, 4*c, time_dim)
        self.mid2 = ResidualBlock(4*c, 4*c, time_dim)
        self.up3 = ResidualBlock(7*c, 3*c, time_dim)
        self.up2 = ResidualBlock(5*c, 2*c, time_dim)
        self.up1 = ResidualBlock(3*c, c, time_dim)
        self.output = nn.Sequential(nn.GroupNorm(8, c), nn.SiLU(), nn.Conv2d(c, 3, 3, padding=1))
        nn.init.zeros_(self.output[-1].weight)
        nn.init.zeros_(self.output[-1].bias)

    def forward(self, images, timesteps):
        time = self.time_mlp(sinusoidal_embedding(timesteps, self.embedding_dim))
        h1 = self.down1(self.input(images), time)
        h2 = self.down2(self.pool1(h1), time)
        h3 = self.down3(self.pool2(h2), time)
        hidden = self.mid2(self.mid1(self.pool3(h3), time), time)
        hidden = self.up3(torch.cat((F.interpolate(hidden, scale_factor=2, mode="nearest"), h3), dim=1), time)
        hidden = self.up2(torch.cat((F.interpolate(hidden, scale_factor=2, mode="nearest"), h2), dim=1), time)
        hidden = self.up1(torch.cat((F.interpolate(hidden, scale_factor=2, mode="nearest"), h1), dim=1), time)
        return self.output(hidden)


class DiffusionModel(nn.Module):
    def __init__(self, image_size=32, base_channels=32, embedding_dim=32, timesteps=200):
        super().__init__()
        if image_size != 32 or base_channels < 8 or base_channels % 8 or timesteps < 2:
            raise ValueError("Use RGB32 images, a positive multiple-of-8 width, and >=2 timesteps.")
        self.image_size = image_size
        self.timesteps = timesteps
        self.network = NoiseUNet(base_channels, embedding_dim)
        # Cosine alpha-bar schedule, discretized into valid DDPM beta values.
        positions = torch.linspace(0, 1, timesteps + 1, dtype=torch.float64)
        alpha_bar = torch.cos((positions + 0.008) / 1.008 * math.pi / 2).square()
        alpha_bar = alpha_bar / alpha_bar[0]
        betas = (1 - alpha_bar[1:] / alpha_bar[:-1]).clamp(1e-5, 0.999).float()
        self.register_buffer("betas", betas)
        self.register_buffer("alpha_bars", (1 - betas).cumprod(0))

    def forward(self, noisy_images, timesteps):
        return self.network(noisy_images, timesteps)

    def add_noise(self, clean, timesteps, noise):
        alpha_bar = self.alpha_bars[timesteps].reshape(-1, 1, 1, 1)
        return alpha_bar.sqrt() * clean + (1 - alpha_bar).sqrt() * noise

    @torch.inference_mode()
    def sample(self, num_samples=16, steps=50, seed=42):
        if type(num_samples) is not int or not 1 <= num_samples <= 256:
            raise ValueError("num_samples must be an integer from 1 to 256.")
        if type(steps) is not int or not 1 <= steps <= self.timesteps:
            raise ValueError(f"steps must be an integer from 1 to {self.timesteps}.")
        if type(seed) is not int or not 0 <= seed <= 2**32 - 1:
            raise ValueError("seed must be an integer from 0 to 4294967295.")
        device = next(self.parameters()).device
        rng = torch.Generator(device="cpu").manual_seed(seed)
        images = torch.randn(num_samples, 3, 32, 32, generator=rng).to(device)
        schedule = torch.linspace(self.timesteps - 1, 0, steps).round().long().tolist()
        mode = self.training
        try:
            self.eval()
            for index, timestep in enumerate(schedule):
                t = torch.full((num_samples,), timestep, device=device, dtype=torch.long)
                noise = self(images, t)
                alpha = self.alpha_bars[timestep]
                clean = ((images - (1-alpha).sqrt() * noise) / alpha.sqrt()).clamp(-1, 1)
                if index == len(schedule) - 1:
                    images = clean
                else:
                    # Recompute epsilon after clipping x0 to maintain x_t identity.
                    noise = (images - alpha.sqrt() * clean) / (1-alpha).sqrt()
                    next_alpha = self.alpha_bars[schedule[index + 1]]
                    images = next_alpha.sqrt() * clean + (1-next_alpha).sqrt() * noise
            if not torch.isfinite(images).all():
                raise FloatingPointError("Non-finite diffusion sample.")
            return images.clamp(-1, 1)
        finally:
            self.train(mode)
