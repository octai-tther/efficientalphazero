"""Frame-stacking behavior of MCTSRollingWindow (pure numpy)."""
import numpy as np

from core.replay_buffer import MCTSRollingWindow


def test_frame_stack_newest_first_and_initial_padding():
    w = MCTSRollingWindow(obs_shape=(3,), frame_stack=2)
    assert w.obs.shape[0] == 3 * 2
    np.testing.assert_array_equal(w.obs, np.zeros(6))

    w.add(np.array([1.0, 2.0, 3.0]), env_state="s0")
    np.testing.assert_array_equal(w.latest_obs(), [1.0, 2.0, 3.0])
    np.testing.assert_array_equal(w.obs, [1, 2, 3, 0, 0, 0])
    assert w.env_state == "s0"

    w.add(np.array([4.0, 5.0, 6.0]), env_state="s1")
    # Newest frame is at the front; previous frame shifted back.
    np.testing.assert_array_equal(w.latest_obs(), [4.0, 5.0, 6.0])
    np.testing.assert_array_equal(w.obs, [4, 5, 6, 1, 2, 3])
    assert w.env_state == "s1"


def test_reward_action_roll_only_when_provided():
    w = MCTSRollingWindow(obs_shape=(2,), frame_stack=3)
    np.testing.assert_array_equal(w.actions, np.ones(3) * -1)
    np.testing.assert_array_equal(w.rewards, np.zeros(3))

    w.add(np.array([1.0, 1.0]), env_state=None)  # no reward / action supplied
    np.testing.assert_array_equal(w.rewards, np.zeros(3))
    np.testing.assert_array_equal(w.actions, np.ones(3) * -1)

    w.add(np.array([2.0, 2.0]), env_state=None, reward=0.5, action=1)
    assert w.rewards[0] == 0.5
    assert w.actions[0] == 1
