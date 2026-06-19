"""Value-support math: DiscreteSupport + the scalar<->categorical transforms.

These are pure functions (no env / no Ray), so they are fully deterministic.
"""
import numpy as np
import torch

from core.util import DiscreteSupport
from config.cartpole import Config


def _cfg():
    return Config(env_seed=0)


def test_discrete_support_shape_and_range():
    ds = DiscreteSupport(0, 22, 1.0)
    assert ds.size == 23
    assert (ds.min, ds.max, ds.delta) == (0, 22, 1.0)
    np.testing.assert_allclose(ds.range, np.arange(0, 23, 1.0))


def test_phi_transform_is_distribution_and_onehot_for_integers():
    cfg = _cfg()
    phi = cfg.phi_transform(torch.tensor([5.0]))
    assert phi.shape == (1, cfg.value_support.size)
    assert torch.allclose(phi.sum(dim=1), torch.ones(1), atol=1e-6)
    # An integer value lands one-hot at index == value (support starts at 0).
    assert torch.argmax(phi, dim=1).item() == 5
    assert torch.allclose(phi.max(), torch.tensor(1.0), atol=1e-6)


def test_phi_inverse_is_left_inverse_on_mixed_batch():
    # Mixed batch: integers (p_high == 0) interleaved with non-integers
    # = the case that exposed the old scatter row-misalignment (B1).
    cfg = _cfg()
    x = torch.tensor([0.0, 3.7, 11.2, 22.0])
    recovered = cfg.phi_inverse_transform(cfg.phi_transform(x.clone()))
    assert torch.allclose(recovered, x, atol=1e-4), recovered


def test_phi_transform_rows_sum_to_one():
    # The misalignment bug also broke normalization (a row could sum to 1.7).
    cfg = _cfg()
    phi = cfg.phi_transform(torch.tensor([0.0, 3.7, 11.2, 22.0]))
    assert torch.allclose(phi.sum(dim=1), torch.ones(4), atol=1e-6)


def test_phi_transform_clamps_out_of_range():
    cfg = _cfg()
    hi = cfg.phi_transform(torch.tensor([1000.0]))
    assert torch.argmax(hi, dim=1).item() == cfg.value_support.max
    lo = cfg.phi_transform(torch.tensor([-1000.0]))
    assert torch.argmax(lo, dim=1).item() == 0


def test_scalar_transform_sign_preserved_and_round_trips():
    cfg = _cfg()
    x = torch.tensor([-50.0, -1.0, 0.0, 1.0, 50.0, 400.0])
    y = cfg.scalar_transform(x.clone())
    nz = x != 0
    assert torch.all(torch.sign(y[nz]) == torch.sign(x[nz]))
    recovered = cfg.inverse_scalar_transform(y.clone())
    assert torch.allclose(recovered, x, atol=1e-3)


def test_inverse_scalar_transform_handles_nan():
    cfg = _cfg()
    out = cfg.inverse_scalar_transform(torch.tensor([float("nan"), 0.0, 5.0]))
    assert not torch.isnan(out).any()
