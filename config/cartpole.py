from copy import deepcopy
from typing import Optional
import numpy as np
import torch.nn as nn
import gymnasium as gym
from gymnasium.spaces import Discrete

from config.base import BaseConfig
from core.model import StandardModel
from core.util import DiscreteSupport


class CartpoleWithTime(gym.Env):
    """CartPole with a normalized timestep feature appended to the observation.

    LEGACY COMPAT SHIM. This wrapper deliberately down-converts the modern
    gymnasium API to the legacy contract that core/ still expects:
      - reset()  -> bare obs        (not the gymnasium (obs, info))
      - step()   -> (obs, reward, done, info)
                    (not the 5-tuple (obs, reward, terminated, truncated, info))
    It exists so the un-ported MCTS core can run against gymnasium during
    modernization / env-integration sanity checks. Once core/ is ported to the
    gymnasium standard (native terminated/truncated + (obs, info) reset), this
    down-conversion should be removed and the env rewritten natively.
    See BUG_HUNT.md "Tech debt / planned refactors" (T1).
    """

    def __init__(self, config=None, seed=None):
        self.env = gym.make("CartPole-v1")

        # Seed the inner env once (on the first reset) so runs are reproducible;
        # later resets advance the seeded stream so episodes still differ. An
        # explicit `seed` (distinct per worker/env) overrides config.env_seed;
        # default None is unseeded. See env_creator / MCTSWorker for the
        # base + worker_rank*num_envs + env_index derivation under Ray.
        if seed is not None:
            self._seed = seed
        else:
            self._seed = config.env_seed if config is not None else None

        self.action_space = Discrete(2)
        s = self.env.observation_space
        self.observation_space = gym.spaces.Box(
            low=np.array(s.low.tolist() + [0.0], dtype=np.float32),
            high=np.array(s.high.tolist() + [1.0], dtype=np.float32),
            shape=(s.shape[0] + 1,),
            dtype=np.float32,
        )

        self.time_step = 0
        self.past_actions = []

    def reset(self, seed=None, **kwargs):
        self.past_actions = []
        self.time_step = 0

        # Apply the configured seed on the first reset (unless the caller passed
        # one), then clear it so later resets continue the seeded RNG stream.
        if seed is None:
            seed = self._seed
            self._seed = None

        # gymnasium reset() returns (obs, info); keep info internal so this
        # wrapper's external contract stays "bare obs" (core/workers.py:41).
        obs, _info = self.env.reset(seed=seed, **kwargs)

        obs_ = np.zeros((self.observation_space.shape[0],), dtype=np.float32)
        obs_[:obs.shape[0]] = obs
        obs_[-1] = self.time_step / 500

        return obs_

    def step(self, action):
        # gymnasium step() returns the 5-tuple; collapse to a single `done` so
        # this wrapper keeps exposing the legacy 4-tuple core/ expects.
        obs, rew, terminated, truncated, info = self.env.step(action)
        done = bool(terminated or truncated)
        self.time_step += 1

        obs_ = np.zeros((self.observation_space.shape[0],), dtype=np.float32)
        obs_[:obs.shape[0]] = obs
        obs_[-1] = self.time_step / 500

        # Penalize only genuine failure (pole fell / out of bounds), not the
        # time-limit truncation — reaching the step limit is a success, so its
        # reward must not be zeroed (it would otherwise bias value targets down).
        score = 0.0 if terminated else rew

        self.past_actions.append(action)
        return (
            obs_,
            score,
            done,
            info,
        )

    def render(self):
        # gymnasium sets render_mode at make() time, not per-call.
        return self.env.render()

    def set_state(self, state):
        self.env = deepcopy(state[0])
        self.time_step = deepcopy(state[1])
        self.past_actions = deepcopy(state[2])
        # Return the FULL observation (inner state + time feature), matching the
        # 5-dim observation_space that reset()/step() emit — not the raw 4-dim
        # CartPole state.
        inner_obs = np.array(list(self.env.unwrapped.state))
        obs_ = np.zeros((self.observation_space.shape[0],), dtype=np.float32)
        obs_[:inner_obs.shape[0]] = inner_obs
        obs_[-1] = self.time_step / 500
        return obs_

    def get_state(self):
        return deepcopy(self.env), deepcopy(self.time_step), deepcopy(self.past_actions)


class Config(BaseConfig):
    def __init__(
            self,
            training_steps: int = 20,
            pretrain_steps: int = 0,
            model_broadcast_interval: int = 5,
            num_sgd_iter: int = 10,
            clear_buffer_after_broadcast: bool = False,
            root_value_targets: bool = False,
            replay_buffer_size: int = 50000,
            demo_buffer_size: int = 0,
            batch_size: int = 512,
            lr: float = 0.2,
            max_grad_norm: float = 5,
            weight_decay: float = 1e-4,
            momentum: float = 0.9,
            c_init: float = 3.0,
            c_base: float = 19652,
            gamma: float = 0.997,
            frame_stack: int = 5,
            max_reward_return: bool = False,
            hash_nodes: bool = False,
            root_dirichlet_alpha: float = 1.5,
            root_exploration_fraction: float = 0.25,
            num_simulations: int = 30,
            num_envs_per_worker: int = 1,
            min_num_episodes_per_worker: int = 2,
            use_dirichlet: bool = True,
            test_use_dirichlet: bool = False,
            value_support: DiscreteSupport = DiscreteSupport(0, 22, 1.0),
            value_transform: bool = True,
            env_seed: int = None,
    ):
        super().__init__(
            training_steps,
            pretrain_steps,
            model_broadcast_interval,
            num_sgd_iter,
            clear_buffer_after_broadcast,
            root_value_targets,
            replay_buffer_size,
            demo_buffer_size,
            batch_size,
            lr,
            max_grad_norm,
            weight_decay,
            momentum,
            c_init,
            c_base,
            gamma,
            frame_stack,
            max_reward_return,
            hash_nodes,
            root_dirichlet_alpha,
            root_exploration_fraction,
            num_simulations,
            num_envs_per_worker,
            min_num_episodes_per_worker,
            use_dirichlet,
            test_use_dirichlet,
            value_support,
            value_transform,
            env_seed
        )

    def create_model(self, device, amp):
        probe_env = self.env_creator()
        obs_shape = probe_env.observation_space.shape
        num_act = probe_env.action_space.n

        model = StandardModel(self, obs_shape, num_act, device, amp)
        size = 512
        model.shared = nn.Sequential(
            nn.Linear(obs_shape[0] * self.frame_stack, size), nn.ReLU(),
            nn.Linear(size, size), nn.ReLU(),
        )
        model.actor = nn.Sequential(
            nn.Linear(size, size), nn.ReLU(),
            nn.Linear(size, size), nn.ReLU(),
            nn.Linear(size, num_act)
        )
        model.critic = nn.Sequential(
            nn.Linear(size, size), nn.ReLU(),
            nn.Linear(size, size), nn.ReLU(),
            nn.Linear(size, self.value_support.size)
        )
        model.to(device)
        return model

    def env_creator(self, seed=None):
        return CartpoleWithTime(self, seed=seed)

