"""Load the trained CIFAR-10 models and encode bounded samples as PNG grids."""

from io import BytesIO
import math
from pathlib import Path
from threading import Lock

from PIL import Image
import torch
from torchvision.utils import make_grid

MODEL_DIR = Path(__file__).resolve().parents[1] / "models"
MAX_SAMPLES = 16
MAX_DIFFUSION_STEPS = 100
MAX_ENERGY_STEPS = 1000
MAX_STEPS_BY_MODEL = {"diffusion": MAX_DIFFUSION_STEPS, "energy": MAX_ENERGY_STEPS}
DEFAULT_STEPS_BY_MODEL = {"diffusion": 50, "energy": 512}
MAX_SEED = 2**32 - 1


def _model_class(model_type):
    # Keep imports local so model validation and test doubles share one loader.
    if model_type == "diffusion":
        from app.diffusion import DiffusionModel
        return DiffusionModel
    if model_type == "energy":
        from app.energy import EnergyModel
        return EnergyModel
    raise ValueError("model_type must be diffusion or energy.")


def _integer(value, name, minimum, maximum):
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"{name} must be an integer from {minimum} to {maximum}.")


def image_grid(images):
    """Map [-1, 1] RGB samples to an 8-bit grid, with two-pixel padding."""
    display = images.detach().cpu().add(1).div(2).clamp(0, 1)
    grid = make_grid(display, nrow=math.ceil(math.sqrt(len(display))), padding=2)
    pixels = grid.mul(255).round().to(torch.uint8).permute(1, 2, 0).numpy()
    return Image.fromarray(pixels)


class AdvancedGenerator:
    """One CPU model with serialized sampling and explicit checkpoint metadata.

    The energy sampler differentiates energy with respect to its image inputs.
    Its call must retain autograd; each model's sample method controls parameter
    gradients and uses a request-local random number generator.
    """

    def __init__(self, model_type, checkpoint_path=None):
        if model_type not in {"diffusion", "energy"}:
            raise ValueError("model_type must be diffusion or energy.")
        self.model_type = model_type
        self.checkpoint_path = Path(checkpoint_path or MODEL_DIR / f"cifar10_{model_type}.pt")
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(
                f"Missing trained checkpoint: {self.checkpoint_path}. "
                "Train the Assignment 4 models before starting the API."
            )
        checkpoint = torch.load(self.checkpoint_path, map_location="cpu", weights_only=True)
        if checkpoint.get("model_type") != model_type or checkpoint.get("dataset") != "CIFAR-10":
            raise ValueError(f"Incompatible CIFAR-10 {model_type} checkpoint.")
        if not isinstance(checkpoint.get("model_config"), dict):
            raise ValueError("Checkpoint must contain a model_config mapping.")
        if not isinstance(checkpoint.get("training_config"), dict):
            raise ValueError("Checkpoint must contain a training_config mapping.")
        self.epoch = checkpoint.get("epoch")
        self.train_count = checkpoint.get("train_count")
        _integer(self.epoch, "checkpoint epoch", 1, 2**31 - 1)
        _integer(self.train_count, "checkpoint train_count", 1, 2**31 - 1)
        self.dataset = checkpoint["dataset"]
        # Module construction initializes parameters before the saved state is
        # loaded. Do not let this initialization consume the caller's CPU RNG.
        with torch.random.fork_rng(devices=[]):
            self.model = _model_class(model_type)(**checkpoint["model_config"])
        timesteps = getattr(self.model, "timesteps", MAX_DIFFUSION_STEPS)
        if model_type == "diffusion" and timesteps < MAX_DIFFUSION_STEPS:
            raise ValueError(
                f"Diffusion checkpoint has {timesteps} timesteps, but the API advertises "
                f"1-{MAX_DIFFUSION_STEPS} sampling steps. Train or provide a checkpoint "
                f"with at least {MAX_DIFFUSION_STEPS} timesteps."
            )
        self.model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        self.model.cpu().eval()
        self._lock = Lock()

    def sample(self, num_samples=4, steps=None, seed=42):
        if steps is None:
            steps = DEFAULT_STEPS_BY_MODEL[self.model_type]
        _integer(num_samples, "num_samples", 1, MAX_SAMPLES)
        _integer(steps, "steps", 1, MAX_STEPS_BY_MODEL[self.model_type])
        _integer(seed, "seed", 0, MAX_SEED)
        with self._lock:
            images = self.model.sample(num_samples=num_samples, steps=steps, seed=seed)
        if not isinstance(images, torch.Tensor) or tuple(images.shape) != (num_samples, 3, 32, 32):
            raise RuntimeError("Model sampler returned an invalid CIFAR-10 image shape.")
        if images.dtype != torch.float32 or not torch.isfinite(images).all():
            raise RuntimeError("Model sampler must return finite float32 images.")
        if images.min().item() < -1.00001 or images.max().item() > 1.00001:
            raise RuntimeError("Model sampler returned images outside [-1, 1].")
        return images.detach()

    def png(self, num_samples=4, steps=None, seed=42):
        stream = BytesIO()
        image_grid(self.sample(num_samples=num_samples, steps=steps, seed=seed)).save(stream, format="PNG")
        return stream.getvalue()

    def headers(self, num_samples, steps, seed):
        headers = {
            "X-Model-Type": self.model_type,
            "X-Dataset": self.dataset,
            "X-Model-Epoch": str(self.epoch),
            "X-Train-Count": str(self.train_count),
            "X-Num-Samples": str(num_samples),
            "X-Seed": str(seed),
            "X-Sampling-Steps": str(steps),
            "X-Image-Size": "32x32",
        }
        if self.model_type == "energy":
            headers["X-Sampling-Jitter"] = str(getattr(self.model, "sampling_jitter", 0))
            headers["X-Energy-Architecture"] = str(getattr(self.model, "architecture", "strided"))
        return headers
