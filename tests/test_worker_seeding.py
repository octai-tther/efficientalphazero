"""B3: per-worker seed derivation. Each env across the fleet gets a distinct,
deterministic seed = base + worker_rank*num_envs + env_index.

MCTSWorker is the plain (non-Ray) base class, so these run without ray.init.
"""
import numpy as np

from config.cartpole import Config
from core.workers import MCTSWorker


def _worker(seed, rank, num_envs=2):
    cfg = Config(env_seed=seed)
    return MCTSWorker(cfg, "cpu", False, num_envs=num_envs, use_dirichlet=False, worker_rank=rank)


def test_distinct_seeds_across_workers_and_envs():
    w0 = _worker(seed=100, rank=0)  # envs seeded 100, 101
    w1 = _worker(seed=100, rank=1)  # envs seeded 102, 103
    obs = [e.reset() for e in (w0.envs + w1.envs)]
    for i in range(len(obs)):
        for j in range(i + 1, len(obs)):
            assert not np.allclose(obs[i], obs[j]), (i, j)


def test_same_base_and_rank_is_reproducible():
    a = _worker(seed=100, rank=0)
    b = _worker(seed=100, rank=0)
    for ea, eb in zip(a.envs, b.envs):
        np.testing.assert_allclose(ea.reset(), eb.reset())


def test_unseeded_when_env_seed_none():
    w = _worker(seed=None, rank=0, num_envs=1)
    assert w.envs[0]._seed is None
