import warnings
warnings.filterwarnings("ignore")

import numpy as np
import gymnasium as gym
from gym_super_mario_bros.smb_env import SuperMarioBrosEnv
from gym_super_mario_bros.actions import SIMPLE_MOVEMENT
from nes_py.wrappers import JoypadSpace


X_MAX   = 3266.0
Y_MAX   = 255.0
DX_MAX  = 12.0
DY_MAX  = 12.0
TIME_MAX = 400.0

STATE_DIM = 8


class GymV21CompatibilityV0(gym.Env):
    def __init__(self, env):
        self.env = env
        self.observation_space = env.observation_space
        self.action_space = env.action_space
        self.metadata = getattr(env, 'metadata', {})
        self.render_mode = getattr(env, 'render_mode', None)

    def reset(self, **kwargs):
        obs = self.env.reset()
        if isinstance(obs, tuple):
            return obs
        return obs, {}

    def step(self, action):
        result = self.env.step(action)
        if len(result) == 4:
            obs, reward, done, info = result
            return obs, reward, done, False, info
        return result

    def render(self):
        return self.env.render()

    def close(self):
        return self.env.close()


SIMPLE_MOVEMENT_ACTIONS = SIMPLE_MOVEMENT

_STAGE_MAP = {
    (1,1):0,(1,2):1,(1,3):2,(1,4):3,
    (2,1):4,(2,2):5,(2,3):6,(2,4):7,
    (3,1):8,(3,2):9,(3,3):10,(3,4):11,
    (4,1):12,(4,2):13,(4,3):14,(4,4):15,
    (5,1):16,(5,2):17,(5,3):18,(5,4):19,
    (6,1):20,(6,2):21,(6,3):22,(6,4):23,
    (7,1):24,(7,2):25,(7,3):26,(7,4):27,
    (8,1):28,(8,2):29,(8,3):30,(8,4):31,
}


def _make_base_env(world, stage, render=False):
    env = SuperMarioBrosEnv(rom_mode="vanilla")
    if render:
        env.render_mode = "human"
    env.reset()
    env._target_world = world
    env._target_stage = stage
    env._target_area = 1
    env = JoypadSpace(env, SIMPLE_MOVEMENT_ACTIONS)
    env = GymV21CompatibilityV0(env)
    return env


def _info_to_state(info, prev_x, prev_y):
    x   = float(info.get("x_pos", 0))
    y   = float(info.get("y_pos", 0))
    dx  = np.clip((x - prev_x) / DX_MAX, -1.0, 1.0)
    dy  = np.clip((y - prev_y) / DY_MAX, -1.0, 1.0)
    t   = float(info.get("time", TIME_MAX)) / TIME_MAX

    status = info.get("status", "small")
    is_small    = 1.0 if status == "small"    else 0.0
    is_tall     = 1.0 if status == "tall"     else 0.0
    is_fireball = 1.0 if status == "fireball" else 0.0

    return np.array([
        np.clip(x / X_MAX, 0.0, 1.0),
        np.clip(y / Y_MAX, 0.0, 1.0),
        dx, dy, t,
        is_small, is_tall, is_fireball,
    ], dtype=np.float32)


_STATUS_RANK = {"small": 0, "tall": 1, "fireball": 2}


class MarioStateEnv(gym.Wrapper):

    def __init__(self, env, skip=4):
        super().__init__(env)
        self.skip = skip
        self._prev_x = 0.0
        self._prev_y = 0.0
        self._last_x      = 0
        self._last_score  = 0
        self._last_coins  = 0
        self._last_status = "small"
        self._max_x       = 0
        self._stuck_count = 0
        self.observation_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(STATE_DIM,), dtype=np.float32
        )

    def _reset_reward_tracking(self, info):
        self._last_x      = info.get("x_pos", 0)
        self._last_score  = info.get("score", 0)
        self._last_coins  = info.get("coins", 0)
        self._last_status = info.get("status", "small")
        self._max_x       = self._last_x
        self._stuck_count = 0

    def _custom_reward(self, info, done):
        reward = 0.0
        x = info.get("x_pos", self._last_x)

        dx = x - self._last_x
        if -20 <= dx <= 20:
            reward += dx * 1.0
        self._last_x = x

        dcoins = info.get("coins", 0) - self._last_coins
        if dcoins > 0:
            reward += dcoins * 5.0
        self._last_coins = info.get("coins", 0)

        dscore = info.get("score", 0) - self._last_score
        if dscore > 0:
            reward += dscore * 0.01
        self._last_score = info.get("score", 0)

        rank_now  = _STATUS_RANK.get(info.get("status", "small"), 0)
        rank_last = _STATUS_RANK.get(self._last_status, 0)
        reward += (rank_now - rank_last) * 10.0
        self._last_status = info.get("status", "small")

        if info.get("flag_get", False):
            reward += 50.0

        if done and not info.get("flag_get", False):
            reward -= 25.0

        reward -= 0.1

        if x > self._max_x:
            self._max_x = x
            self._stuck_count = 0
        else:
            self._stuck_count += 1
            if self._stuck_count >= 60:
                reward -= 1.0

        return reward

    def reset(self, **kwargs):
        _, info = self.env.reset(**kwargs)
        self._prev_x = float(info.get("x_pos", 0))
        self._prev_y = float(info.get("y_pos", 0))
        self._reset_reward_tracking(info)
        state = _info_to_state(info, self._prev_x, self._prev_y)
        return state, info

    def step(self, action):
        total_reward = 0.0
        info = {}
        terminated, truncated = False, False
        for _ in range(self.skip):
            _, _, terminated, truncated, info = self.env.step(action)
            if terminated or truncated:
                break

        done = terminated or truncated
        total_reward = self._custom_reward(info, done)

        x = float(info.get("x_pos", self._prev_x))
        y = float(info.get("y_pos", self._prev_y))
        state = _info_to_state(info, self._prev_x, self._prev_y)
        self._prev_x = x
        self._prev_y = y

        return state, total_reward, terminated, truncated, info


def make_env(world=1, stage=1, skip=4, render=False):
    env = _make_base_env(world, stage, render=render)
    env = MarioStateEnv(env, skip=skip)
    return env
