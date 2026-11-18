"""Check energy signs, input-gradient sampling, replay and real updates."""

import pytest
import torch

from app.energy import EnergyModel, ReplayBuffer, train_step

torch.set_num_threads(2)


def test_energy_shape_and_input_gradients():
    model = EnergyModel()
    images = torch.zeros(3, 3, 32, 32, requires_grad=True)
    energies = model(images)
    assert energies.shape == (3, 1)
    gradients, = torch.autograd.grad(energies.sum(), images)
    assert gradients.shape == images.shape and torch.isfinite(gradients).all()
    assert gradients.abs().sum() > 0


def test_sampling_preserves_modes_flags_gradients_and_global_rng():
    model = EnergyModel()
    parameters = list(model.parameters())
    parameters[0].requires_grad_(False)
    parameters[1].grad = torch.ones_like(parameters[1])
    flags = [parameter.requires_grad for parameter in parameters]
    states = {key: value.clone() for key, value in model.state_dict().items()}
    rng = torch.random.get_rng_state().clone()
    model.train()
    model.layers[1].eval()
    modes = [module.training for module in model.modules()]
    with torch.inference_mode():
        samples = model.sample(2, steps=3, seed=42)
    assert samples.shape == (2, 3, 32, 32) and samples.dtype == torch.float32
    assert not samples.requires_grad and torch.isfinite(samples).all()
    assert -1 <= samples.min() <= samples.max() <= 1
    assert torch.equal(samples, model.sample(2, steps=3, seed=42))
    assert not torch.equal(samples, model.sample(2, steps=3, seed=43))
    assert torch.equal(rng, torch.random.get_rng_state())
    assert flags == [parameter.requires_grad for parameter in parameters]
    assert modes == [module.training for module in model.modules()]
    assert torch.equal(parameters[1].grad, torch.ones_like(parameters[1]))
    assert all(parameter.grad is None for parameter in parameters[2:])
    assert all(torch.equal(states[key], value) for key, value in model.state_dict().items())


def test_langevin_descends_energy_without_noise():
    model = EnergyModel(step_size=0.1, noise_std=0)
    # A known linear energy makes the gradient direction observable without
    # relying on a random network's tiny initial derivatives.
    model.layers = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(3072, 1, bias=False))
    with torch.no_grad():
        model.layers[1].weight.fill_(0.01)
    initial = torch.zeros(2, 3, 32, 32)
    before = model(initial).detach().mean()
    after = model(model.langevin(initial, steps=3)).detach().mean()
    assert after < before


def test_training_updates_weights_and_replay_without_graphs():
    model = EnergyModel()
    originals = [parameter.detach().clone() for parameter in model.parameters()]
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    replay = ReplayBuffer(capacity=5)
    real = torch.rand(3, 3, 32, 32).mul(2).sub(1)
    first = train_step(model, real, optimizer, replay, steps=2)
    train_step(model, real[:2], optimizer, replay, steps=2)
    assert len(replay.images) == 5 and not replay.images.requires_grad
    assert any(not torch.equal(old, new) for old, new in zip(originals, model.parameters()))
    assert first["loss"] == pytest.approx(first["contrastive_loss"] + first["regularization_loss"])
    assert first["contrastive_loss"] == pytest.approx(first["real_energy"] - first["negative_energy"])
    assert all(torch.isfinite(torch.tensor(value)) for value in first.values())
    assert all(parameter.requires_grad for parameter in model.parameters())


@pytest.mark.parametrize("kwargs", [{"num_samples": 0}, {"num_samples": True},
                                  {"steps": 0}, {"steps": True}, {"seed": -1}, {"seed": True}])
def test_invalid_sampling_parameters(kwargs):
    with pytest.raises(ValueError):
        EnergyModel().sample(**kwargs)


def test_nonfinite_sampling_fails_and_restores_model():
    model = EnergyModel().train()
    with torch.no_grad():
        next(model.parameters()).fill_(float("nan"))
    with pytest.raises(FloatingPointError):
        model.sample(1, steps=1)
    assert model.training and all(parameter.requires_grad for parameter in model.parameters())
