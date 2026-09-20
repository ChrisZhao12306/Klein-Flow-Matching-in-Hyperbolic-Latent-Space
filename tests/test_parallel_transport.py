"""CPU regressions for the exact transport used by default Heun sampling."""
from unittest.mock import Mock

import pytest
import torch

from flow_klein.geometry.klein import Klein
from flow_klein.models.flow_matching import KleinFlowMatching


def inner(x, u, v):
    denominator = 1 - (x * x).sum(-1)
    return ((u * v).sum(-1) / denominator
            + (x * u).sum(-1) * (x * v).sum(-1) / denominator.square())


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("dimension", [2, 64])
def test_transport_identities(dtype, dimension):
    generator = torch.Generator().manual_seed(1432)
    tolerance = 2e-5 if dtype == torch.float32 else 1e-10

    def random(shape):
        return torch.randn(shape, generator=generator, dtype=dtype)

    x, y = random((12, dimension)), random((12, dimension))
    radii = torch.linspace(0, 0.85, 12, dtype=dtype).unsqueeze(-1)
    x = x / x.norm(dim=-1, keepdim=True) * radii
    y = y / y.norm(dim=-1, keepdim=True) * radii.flip(0)
    u, v = random(x.shape), random(x.shape)
    klein = Klein()
    transported_u, transported_v = klein.ptransp(x, y, u), klein.ptransp(x, y, v)
    torch.testing.assert_close(klein.ptransp(x, x, v), v, rtol=tolerance, atol=tolerance)
    torch.testing.assert_close(inner(y, transported_u, transported_v), inner(x, u, v),
                               rtol=tolerance, atol=tolerance)
    torch.testing.assert_close(klein.ptransp(y, x, transported_v), v,
                               rtol=tolerance, atol=tolerance)
    torch.testing.assert_close(klein.ptransp(x, y, torch.zeros_like(v)), torch.zeros_like(v))
    origin = torch.zeros_like(x)
    torch.testing.assert_close(klein.ptransp0(x, v), klein.ptransp(origin, x, v))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_reported_same_point_regression(dtype):
    x = torch.tensor([0.2, 0.1], dtype=dtype)
    v = torch.tensor([0.1, -0.2], dtype=dtype)
    torch.testing.assert_close(Klein().ptransp(x, x, v), v)


class ConstantFieldFlow(KleinFlowMatching):
    """Use the actual Heun loop with a deterministic base and coordinate field."""
    def __init__(self):
        torch.nn.Module.__init__(self)
        self.klein = Klein()
        self.device = "cpu"
        self.num_timesteps = 4

    def sample_base(self, batch_size):
        return torch.tensor([[0.2, 0.1]], dtype=torch.float64).expand(batch_size, -1).clone()

    def _predict_velocity(self, x, t, c, guidance_scale=None):
        return x.new_tensor([0.1, -0.2]).expand_as(x)

    def denormalize_from_model_space(self, x):
        return x


def test_heun_default_and_explicit_dispatch(monkeypatch):
    model = ConstantFieldFlow()
    exact = Mock(wraps=model.klein.ptransp)
    legacy = Mock(wraps=model.klein.ptransp_legacy)
    monkeypatch.setattr(model.klein, "ptransp", exact)
    monkeypatch.setattr(model.klein, "ptransp_legacy", legacy)
    conditions = torch.zeros(2, 3)
    default = model.sample_heun(conditions)
    assert exact.call_count == model.num_timesteps
    legacy.assert_not_called()
    explicit = model.sample_heun(conditions, ptransp_mode="lorentz")
    torch.testing.assert_close(default, explicit, rtol=0, atol=0)
    assert exact.call_count == 2 * model.num_timesteps
    legacy.assert_not_called()
    old_output = model.sample_heun(conditions, ptransp_mode="legacy")
    assert legacy.call_count == model.num_timesteps
    assert torch.isfinite(old_output).all()
    with pytest.raises(ValueError, match="ptransp_mode"):
        model.sample_heun(conditions, ptransp_mode="unknown")
