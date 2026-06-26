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


class _FakeInner:
    """
    Stand-in for the wrapped gymnasium env: returns the modern 5-tuple
    (obs, reward, terminated, truncated, info) so the test can drive terminated
    vs truncated independently.
    CartpoleWithTime down-converts it to the legacy4-tuple until removal/upgrade
    """

    term = False
    trunc = False

    def step(self, action):
        return np.zeros(4, dtype=np.float32), 1.0, self.term, self.trunc, {}


def test_truncation_is_not_penalized():
    # B2: only genuine failure (terminated) zeroes the reward; hitting the
    # time limit (truncated) is a success and must keep its reward.
    env = CartpoleWithTime()
    env.reset(seed=0)
    env.env = _FakeInner()

    env.env.term, env.env.trunc = True, False    # pole fell -> failure
    _, score, done, _ = env.step(0)
    assert done is True and score == 0.0

    env.env.term, env.env.trunc = False, True    # time-limit -> success
    _, score, done, _ = env.step(0)
    assert done is True and score == 1.0

    env.env.term, env.env.trunc = False, False   # ongoing
    _, score, done, _ = env.step(0)
    assert done is False and score == 1.0


def test_env_seed_makes_episode_stream_reproducible():
    # B3: env_seed (via env_creator) seeds the inner env, so two same-seeded
    # envs produce the same episode stream (first reset and the next).
    from config.cartpole import Config

    cfg = Config(env_seed=123)
    e1, e2 = cfg.env_creator(), cfg.env_creator()
    np.testing.assert_allclose(e1.reset(), e2.reset())
    np.testing.assert_allclose(e1.reset(), e2.reset())


def test_different_env_seed_differs():
    from config.cartpole import Config

    a = Config(env_seed=1).env_creator().reset()
    b = Config(env_seed=2).env_creator().reset()
    assert not np.allclose(a, b)


def test_set_state_returns_full_5dim_obs():
    # B10: set_state's returned obs must match observation_space (5-dim, with
    # the time feature), not the raw 4-dim inner CartPole state.
    env = CartpoleWithTime()
    env.reset(seed=0)
    env.step(1)
    env.step(1)  # advance time_step to 2
    obs = env.set_state(env.get_state())

    assert obs.shape == (5,)
    assert obs.dtype == np.float32
    inner = np.array(list(env.env.unwrapped.state), dtype=np.float32)
    np.testing.assert_allclose(obs[:4], inner)
    assert np.isclose(obs[-1], 2 / 500)  # time feature restored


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
