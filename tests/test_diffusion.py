"""Numerical checks for the diffusion process and inference state isolation."""

import math

import torch

from app.diffusion import DiffusionModel, sinusoidal_embedding


def test_written_embedding_matches_implementation():
    actual = sinusoidal_embedding(torch.tensor([1]), 8)[0]
    expected = torch.tensor([v for frequency in [1, .1, .01, .001]
                             for v in [math.sin(frequency), math.cos(frequency)]])
    torch.testing.assert_close(actual, expected)


def test_forward_noise_uses_each_samples_time_independently():
    model = DiffusionModel(base_channels=8, timesteps=10)
    clean = torch.zeros(2,3,32,32)
    noise = torch.ones_like(clean)
    t = torch.tensor([0,9])
    actual = model.add_noise(clean, t, noise)
    torch.testing.assert_close(actual[:,0,0,0], (1-model.alpha_bars[t]).sqrt())
    torch.testing.assert_close(model.add_noise(clean[:1], t[:1], noise[:1]), actual[:1])
    assert (model.alpha_bars[1:] < model.alpha_bars[:-1]).all()


def test_training_step_reaches_network_and_sampling_preserves_state():
    model = DiffusionModel(base_channels=8, timesteps=10)
    clean = torch.rand(2,3,32,32)*2-1
    t = torch.tensor([1,7])
    noise = torch.randn_like(clean)
    loss = torch.nn.functional.mse_loss(model(model.add_noise(clean,t,noise),t),noise)
    loss.backward()
    assert model.network.output[-1].weight.grad.abs().sum() > 0
    before = {k:v.clone() for k,v in model.state_dict().items()}
    rng_before = torch.random.get_rng_state().clone()
    samples = model.sample(2, 4, 123)
    assert model.training
    assert samples.shape == (2,3,32,32)
    assert torch.isfinite(samples).all() and samples.min() >= -1 and samples.max() <= 1
    torch.testing.assert_close(model.sample(2,4,123), samples, rtol=0, atol=0)
    assert not torch.equal(model.sample(2,4,124), samples)
    assert torch.equal(rng_before,torch.random.get_rng_state())
    for key,value in model.state_dict().items():
        torch.testing.assert_close(value,before[key],rtol=0,atol=0)
