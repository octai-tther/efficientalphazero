"""CartpoleWithTime: the legacy gym-style contract MCTS depends on."""
import numpy as np

from config.cartpole import CartpoleWithTime


def test_reset_returns_bare_obs():
    env = CartpoleWithTime()
    obs = env.reset(seed=0)
    assert isinstance(obs, np.ndarray)
    assert obs.shape == (5,)
    assert obs.dtype == np.float32
    assert obs[-1] == 0.0  # time feature starts at 0
    assert env.observation_space.shape == (5,)
    assert env.action_space.n == 2


def test_step_returns_legacy_4_tuple():
    env = CartpoleWithTime()
    env.reset(seed=0)
    out = env.step(0)
    assert len(out) == 4  # (obs, score, done, info) — NOT the gymnasium 5-tuple
    obs, score, done, info = out
    assert obs.shape == (5,)
    assert isinstance(done, bool)
    assert isinstance(info, dict)
    assert np.isclose(obs[-1], 1 / 500)  # time advanced exactly one step


def test_get_set_state_round_trip_is_deterministic():
    env = CartpoleWithTime()
    env.reset(seed=0)
    env.step(1)  # advance into the episode
    snapshot = env.get_state()

    env.set_state(snapshot)
    a = env.step(1)
    env.set_state(snapshot)
    b = env.step(1)

    np.testing.assert_allclose(a[0], b[0])  # identical obs
    assert a[1] == b[1]                      # identical reward
    assert a[2] == b[2]                      # identical done
