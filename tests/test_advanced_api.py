"""Checkpoint loading, RGB image endpoints and sampling request boundaries."""

from io import BytesIO
import math

from fastapi.testclient import TestClient
from PIL import Image
import pytest
import torch

import app.advanced_generator as advanced
from app.main import app


class TinyModel(torch.nn.Module):
    """A deterministic fixture that also exercises energy input gradients."""

    def __init__(self, bias=0.0):
        super().__init__()
        self.bias = torch.nn.Parameter(torch.randn(()) + bias)

    def sample(self, num_samples, steps, seed):
        noise = torch.randn(num_samples, 3, 32, 32,
                            generator=torch.Generator().manual_seed(seed))
        noise.requires_grad_(True)
        gradient, = torch.autograd.grad((noise.square() + self.bias).sum(), noise)
        return (noise - gradient * steps / 1000).tanh().detach()


@pytest.fixture
def checkpoints(tmp_path, monkeypatch):
    monkeypatch.setattr(advanced, "_model_class", lambda _: TinyModel)
    paths = {}
    for model_type in ("diffusion", "energy"):
        path = tmp_path / f"{model_type}.pt"
        torch.save({
            "model_type": model_type,
            "model_config": {"bias": 0.25},
            "model_state_dict": {"bias": torch.tensor(0.5)},
            "epoch": 3,
            "dataset": "CIFAR-10",
            "train_count": 1234,
            "training_config": {"fixture": True},
        }, path)
        paths[model_type] = path
    return paths


@pytest.fixture
def endpoint_client(checkpoints):
    app.state.diffusion_generator = advanced.AdvancedGenerator("diffusion", checkpoints["diffusion"])
    app.state.energy_generator = advanced.AdvancedGenerator("energy", checkpoints["energy"])
    # Entering TestClient runs the production lifespan; unit endpoint tests call
    # the ASGI application directly without entering that context manager.
    return TestClient(app, raise_server_exceptions=True)


@pytest.mark.parametrize("model_type", ["diffusion", "energy"])
def test_checkpoint_and_local_sampling_rng(checkpoints, model_type):
    rng_before = torch.random.get_rng_state().clone()
    service = advanced.AdvancedGenerator(model_type, checkpoints[model_type])
    assert torch.equal(rng_before, torch.random.get_rng_state())
    assert service.model.bias.item() == 0.5
    assert service.epoch == 3 and service.train_count == 1234
    assert not service.model.training
    assert next(service.model.parameters()).device.type == "cpu"
    before = {name: value.clone() for name, value in service.model.state_dict().items()}
    samples = service.sample(num_samples=7, steps=4, seed=42)
    assert samples.shape == (7, 3, 32, 32) and samples.dtype == torch.float32
    assert torch.isfinite(samples).all() and -1 <= samples.min() <= samples.max() <= 1
    assert torch.equal(samples, service.sample(num_samples=7, steps=4, seed=42))
    assert not torch.equal(samples, service.sample(num_samples=7, steps=4, seed=43))
    assert torch.equal(rng_before, torch.random.get_rng_state())
    assert all(torch.equal(before[name], value) for name, value in service.model.state_dict().items())


@pytest.mark.parametrize("model_type", ["diffusion", "energy"])
@pytest.mark.parametrize("count", [1, 7, 16])
def test_rgb_endpoint_grid_and_metadata(endpoint_client, model_type, count):
    payload = {"num_samples": count, "steps": 4, "seed": 123}
    response = endpoint_client.post(f"/generate-{model_type}", json=payload)
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/png"
    for name, expected in {
        "x-model-type": model_type, "x-dataset": "CIFAR-10", "x-model-epoch": "3",
        "x-train-count": "1234", "x-num-samples": str(count), "x-seed": "123",
        "x-sampling-steps": "4", "x-image-size": "32x32",
    }.items():
        assert response.headers[name] == expected
    if model_type == "energy":
        assert response.headers["x-sampling-jitter"] == "0"
        assert response.headers["x-energy-architecture"] == "strided"
    else:
        assert "x-sampling-jitter" not in response.headers
        assert "x-energy-architecture" not in response.headers
    columns = math.ceil(math.sqrt(count))
    rows = math.ceil(count / columns)
    dimensions = (32, 32) if count == 1 else (columns * 34 + 2, rows * 34 + 2)
    with Image.open(BytesIO(response.content)) as image:
        assert image.format == "PNG" and image.mode == "RGB" and image.size == dimensions
    duplicate = endpoint_client.post(f"/generate-{model_type}", json=payload)
    assert duplicate.content == response.content


@pytest.mark.parametrize("model_type,default_steps", [("diffusion", "50"), ("energy", "512")])
def test_defaults(endpoint_client, model_type, default_steps):
    response = endpoint_client.post(f"/generate-{model_type}", json={})
    assert response.status_code == 200
    assert response.headers["x-sampling-steps"] == default_steps
    assert response.headers["x-num-samples"] == "4"
    assert response.headers["x-seed"] == "42"


@pytest.mark.parametrize("model_type", ["diffusion", "energy"])
@pytest.mark.parametrize("payload", [
    {"num_samples": 0}, {"num_samples": 17}, {"num_samples": -1},
    {"num_samples": True}, {"num_samples": 1.0}, {"num_samples": "4"}, {"num_samples": None},
    {"steps": 0}, {"steps": 1001}, {"steps": True}, {"steps": 2.5}, {"steps": "4"},
    {"seed": -1}, {"seed": 2**32}, {"seed": True}, {"seed": 1.5}, {"seed": "42"},
])
def test_strict_invalid_http_parameters(endpoint_client, model_type, payload):
    assert endpoint_client.post(f"/generate-{model_type}", json=payload).status_code == 422


def test_model_specific_step_limits(endpoint_client):
    assert endpoint_client.post("/generate-diffusion", json={"steps": 100}).status_code == 200
    assert endpoint_client.post("/generate-diffusion", json={"steps": 101}).status_code == 422
    assert endpoint_client.post("/generate-energy", json={"steps": 1000}).status_code == 200
    assert endpoint_client.post("/generate-energy", json={"steps": 1001}).status_code == 422


@pytest.mark.parametrize("payload", [
    {"num_samples": True}, {"num_samples": 17}, {"steps": "3"},
    {"steps": 1001}, {"seed": 2**32}, {"seed": False},
])
def test_service_validation(checkpoints, payload):
    service = advanced.AdvancedGenerator("energy", checkpoints["energy"])
    with pytest.raises(ValueError, match="must be an integer"):
        service.sample(**payload)


@pytest.mark.parametrize("field,value", [
    ("model_type", "mnist"), ("dataset", "MNIST"), ("model_config", None),
    ("training_config", None), ("epoch", 0), ("train_count", True),
])
def test_incompatible_checkpoint_rejected(checkpoints, field, value):
    path = checkpoints["diffusion"]
    checkpoint = torch.load(path, weights_only=True)
    checkpoint[field] = value
    torch.save(checkpoint, path)
    with pytest.raises(ValueError):
        advanced.AdvancedGenerator("diffusion", path)


def test_missing_checkpoint_has_actionable_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="Train the Assignment 4 models"):
        advanced.AdvancedGenerator("energy", tmp_path / "absent.pt")


@pytest.mark.parametrize("timesteps", [20, 100])
def test_api_checkpoint_schedule_covers_advertised_step_limit(tmp_path, timesteps):
    from app.diffusion import DiffusionModel

    config = {"base_channels": 8, "timesteps": timesteps}
    # Small schedules remain valid for the standalone training/model API.
    model = DiffusionModel(**config)
    path = tmp_path / f"diffusion_t{timesteps}.pt"
    torch.save({
        "model_type": "diffusion", "model_config": config,
        "model_state_dict": model.state_dict(), "epoch": 1,
        "dataset": "CIFAR-10", "train_count": 128, "training_config": {},
    }, path)
    before_rng = torch.random.get_rng_state().clone()
    if timesteps < advanced.MAX_DIFFUSION_STEPS:
        with pytest.raises(ValueError, match="Train or provide a checkpoint with at least 100 timesteps"):
            advanced.AdvancedGenerator("diffusion", path)
    else:
        service = advanced.AdvancedGenerator("diffusion", path)
        assert service.model.timesteps == advanced.MAX_DIFFUSION_STEPS
    assert torch.equal(before_rng, torch.random.get_rng_state())


@pytest.mark.parametrize("architecture,sampling_jitter", [
    ("strided", 0), ("avgpool", 0), ("avgpool", 2),
])
def test_real_energy_checkpoint_architecture_loads_and_serves_png(tmp_path, architecture, sampling_jitter):
    from app.energy import EnergyModel

    # A legacy checkpoint has no architecture field and must retain strided
    # behavior. New checkpoints explicitly select the avgpool architecture.
    config = {"base_channels": 4}
    if architecture == "avgpool":
        config["architecture"] = architecture
    if sampling_jitter:
        config["sampling_jitter"] = sampling_jitter
    model = EnergyModel(**config)
    path = tmp_path / f"energy_{architecture}.pt"
    torch.save({
        "model_type": "energy", "model_config": config,
        "model_state_dict": model.state_dict(), "epoch": 1,
        "dataset": "CIFAR-10", "train_count": 128, "training_config": {},
    }, path)
    service = advanced.AdvancedGenerator("energy", path)
    assert service.model.architecture == architecture
    assert service.model.sampling_jitter == sampling_jitter
    assert all(torch.equal(value, service.model.state_dict()[key])
               for key, value in model.state_dict().items())
    app.state.energy_generator = service
    connection = TestClient(app)
    payload = {"num_samples": 4, "steps": 3, "seed": 67}
    response = connection.post("/generate-energy", json=payload)
    assert response.status_code == 200 and response.headers["content-type"] == "image/png"
    assert response.headers["x-model-type"] == "energy"
    assert response.headers["x-sampling-steps"] == "3"
    assert response.headers["x-energy-architecture"] == architecture
    assert response.headers["x-sampling-jitter"] == str(sampling_jitter)
    with Image.open(BytesIO(response.content)) as image:
        assert image.mode == "RGB" and image.size == (70, 70)
    assert response.content == connection.post("/generate-energy", json=payload).content


def test_previous_basic_routes(endpoint_client):
    assert endpoint_client.get("/").json() == {"Hello": "World"}
    response = endpoint_client.post("/generate", json={"start_word": "the", "length": 8})
    assert response.status_code == 200 and response.json()["generated_text"].split()[0] == "the"
    expected = {"/", "/generate", "/embedding", "/classify", "/generate-image",
                "/generate-diffusion", "/generate-energy"}
    assert expected.issubset(endpoint_client.get("/openapi.json").json()["paths"])


@pytest.mark.parametrize("model_type", ["diffusion", "energy"])
def test_trained_checkpoint_sampling_preserves_rng(model_type):
    path = advanced.MODEL_DIR / f"cifar10_{model_type}.pt"
    if not path.exists():
        pytest.skip("Trained Assignment 4 checkpoint has not been produced yet.")
    before_rng = torch.random.get_rng_state().clone()
    service = advanced.AdvancedGenerator(model_type, path)
    before_state = {name: value.clone() for name, value in service.model.state_dict().items()}
    images = service.sample(num_samples=2, steps=2, seed=1234)
    assert images.shape == (2, 3, 32, 32)
    assert torch.equal(images, service.sample(num_samples=2, steps=2, seed=1234))
    assert not torch.equal(images, service.sample(num_samples=2, steps=2, seed=4321))
    assert torch.equal(before_rng, torch.random.get_rng_state())
    assert all(torch.equal(before_state[name], value) for name, value in service.model.state_dict().items())
