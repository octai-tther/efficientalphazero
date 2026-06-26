"""Shared pytest fixtures.

The repo root is added to sys.path via `pythonpath = .` in pytest.ini, so tests
can `import config...` / `import core...` directly.
"""
import types

import pytest


@pytest.fixture
def smoke_config():
    """A CartPole Config shrunk so the end-to-end Ray run finishes quickly."""
    from config.cartpole import Config

    cfg = Config(env_seed=0)
    cfg.training_steps = 2
    cfg.num_sgd_iter = 1
    cfg.model_broadcast_interval = 1
    cfg.batch_size = 16
    cfg.frame_stack = 1
    cfg.num_simulations = 2
    cfg.num_envs_per_worker = 1
    cfg.min_num_episodes_per_worker = 1
    cfg.use_dirichlet = False
    cfg.test_use_dirichlet = False
    return cfg


@pytest.fixture
def args_ns():
    """Stand-in for the argparse `args` namespace that train()/test() expect."""
    return types.SimpleNamespace(
        amp=False,
        device_workers="cpu",
        device_trainer="cpu",
        # 2 workers so the smoke run exercises the all-workers barrier (B7) and
        # per-worker seed derivation (B3) end to end.
        num_rollout_workers=2,
        # num_cpus is honored by ray.init (B5) and must cover the concurrent actors
        # (ReplayBuffer + SharedStorage + 2 rollout workers). Ray oversubscribes
        # logical CPUs, so this is machine-safe.
        num_cpus=6,
        num_gpus=0,
        num_cpus_per_worker=1,
        num_gpus_per_worker=0,
        num_test_episodes=2,
    )


class _NullWriter:
    """Minimal SummaryWriter stand-in (only add_scalar is used by train())."""

    def add_scalar(self, *args, **kwargs):
        pass


@pytest.fixture
def null_writer():
    return _NullWriter()
