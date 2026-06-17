"""A single MCTS.search() over the CartPole sim env, without Ray.

Exercises the state-clone contract (set_state -> step -> get_state) that the
batch tree relies on, plus the search return shapes.
"""
from copy import deepcopy

import numpy as np
import torch

from config.cartpole import Config
from core.mcts import BatchTree, MCTS
from core.replay_buffer import MCTSRollingWindow


def test_single_search_returns_valid_distribution():
    cfg = Config(env_seed=0)
    cfg.num_simulations = 4
    cfg.use_dirichlet = False
    torch.manual_seed(0)
    np.random.seed(0)

    model = cfg.create_model("cpu", amp=False)
    model.eval()

    env = cfg.env_creator()
    window = MCTSRollingWindow(cfg.obs_shape, cfg.frame_stack)
    window.add(env.reset(seed=0), env.get_state())

    roots = BatchTree(1, env.action_space.n, cfg)
    priors, _ = model.compute_priors_and_values([window])
    roots.prepare([window], cfg.root_exploration_fraction, priors, None)

    dists, vals = MCTS(cfg, model).search(roots, deepcopy([window]))

    assert len(dists) == 1
    assert len(dists[0]) == env.action_space.n
    assert np.sum(dists[0]) > 0          # visits accrued to the root's children
    assert np.isfinite(vals[0])
