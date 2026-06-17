"""StandardModel forward pass + compute_priors_and_values on CPU."""
import numpy as np
import torch

from config.cartpole import Config
from core.replay_buffer import MCTSRollingWindow


def _build(frame_stack=1):
    cfg = Config(env_seed=0)
    cfg.frame_stack = frame_stack
    torch.manual_seed(0)
    model = cfg.create_model("cpu", amp=False)
    model.eval()
    return cfg, model


def test_forward_shapes():
    cfg, model = _build(frame_stack=1)
    obs_dim = cfg.obs_shape[0] * cfg.frame_stack
    p, v = model.forward(torch.zeros(4, obs_dim))
    assert p.shape == (4, cfg.action_shape)
    assert v.shape == (4, cfg.value_support.size)


def test_compute_priors_and_values():
    cfg, model = _build(frame_stack=1)
    windows = []
    for _ in range(3):
        w = MCTSRollingWindow(cfg.obs_shape, cfg.frame_stack)
        w.add(np.zeros(cfg.obs_shape[0], dtype=np.float32), env_state=None)
        windows.append(w)

    priors, values = model.compute_priors_and_values(windows)
    assert priors.shape == (3, cfg.action_shape)
    np.testing.assert_allclose(priors.sum(axis=1), np.ones(3), atol=1e-5)
    assert values.shape == (3,)
    assert np.all(np.isfinite(values))
