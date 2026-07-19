import warnings
warnings.filterwarnings("ignore")

import os
import sys
import cv2
import numpy as np
import torch
import gymnasium as gym
from gymnasium import spaces
from dataclasses import dataclass

import pygame
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack, VecTransposeImage
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import BaseCallback

from gym_super_mario_bros.smb_env import SuperMarioBrosEnv
from gym_super_mario_bros.actions import SIMPLE_MOVEMENT
from nes_py.wrappers import JoypadSpace

# ── Konfiguration ──────────────────────────────────────────────────────────────
DEVICE      = "mps" if torch.backends.mps.is_available() else "cpu"
SAVE_FILE   = "sb3_checkpoint"
N_ENVS      = 8
FRAME_SKIP  = 4
TOTAL_STEPS = 30_000_000


# ── Reward-Konfiguration ──────────────────────────────────────────────────────
@dataclass
class RewardConfig:
    x_weight:      float = 1.0
    coin_weight:   float = 5.0
    score_weight:  float = 0.01
    status_weight: float = 10.0
    flag_bonus:    float = 50.0
    death_penalty: float = 25.0
    time_penalty:  float = 0.1
    stuck_penalty: float = 1.0
    stuck_steps:   int   = 60

_STATUS_RANK = {"small": 0, "tall": 1, "fireball": 2}


# ── Gymnasium-kompatibler Wrapper ──────────────────────────────────────────────
class MarioEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"]}

    def __init__(self, config: RewardConfig | None = None):
        raw = SuperMarioBrosEnv(rom_mode="vanilla")
        self.env = JoypadSpace(raw, SIMPLE_MOVEMENT)
        self.observation_space = spaces.Box(low=0, high=255, shape=(84, 84, 1), dtype=np.uint8)
        self.action_space = spaces.Discrete(len(SIMPLE_MOVEMENT))
        self.last_raw = np.zeros((240, 256, 3), dtype=np.uint8)
        self.cfg = config or RewardConfig()
        self._reset_tracking()

    def _reset_tracking(self):
        self._last_x      = 0
        self._last_score  = 0
        self._last_coins  = 0
        self._last_status = "small"
        self._max_x       = 0
        self._stuck_count = 0

    def _preprocess(self, obs):
        gray = cv2.cvtColor(obs, cv2.COLOR_RGB2GRAY)
        resized = cv2.resize(gray, (84, 84), interpolation=cv2.INTER_AREA)
        return resized[:, :, np.newaxis]

    def _compute_reward(self, info, terminated):
        cfg    = self.cfg
        reward = 0.0

        x = info.get("x_pos", self._last_x)

        # Fortschritt nach rechts
        dx = x - self._last_x
        if -20 <= dx <= 20:
            reward += dx * cfg.x_weight
        self._last_x = x

        # Münzen
        dcoins = info.get("coins", 0) - self._last_coins
        if dcoins > 0:
            reward += dcoins * cfg.coin_weight
        self._last_coins = info.get("coins", 0)

        # Score
        dscore = info.get("score", 0) - self._last_score
        if dscore > 0:
            reward += dscore * cfg.score_weight
        self._last_score = info.get("score", 0)

        # Power-Up-Wechsel
        rank_now  = _STATUS_RANK.get(info.get("status", "small"), 0)
        rank_last = _STATUS_RANK.get(self._last_status, 0)
        reward += (rank_now - rank_last) * cfg.status_weight
        self._last_status = info.get("status", "small")

        # Flagge
        if info.get("flag_get", False):
            reward += cfg.flag_bonus

        # Tod
        if terminated and not info.get("flag_get", False):
            reward -= cfg.death_penalty

        # Zeitstrafe pro Schritt
        reward -= cfg.time_penalty

        # Anti-Stuck
        if x > self._max_x:
            self._max_x       = x
            self._stuck_count = 0
        else:
            self._stuck_count += 1
            if self._stuck_count >= cfg.stuck_steps:
                reward -= cfg.stuck_penalty

        return reward

    def reset(self, **kwargs):
        obs, info = self.env.reset()
        self.last_raw   = obs
        self.raw_frames = [obs]
        self._reset_tracking()
        return self._preprocess(obs), info

    def step(self, action):
        self.raw_frames        = []
        terminated = truncated = False
        for _ in range(FRAME_SKIP):
            obs, _, terminated, truncated, info = self.env.step(action)
            self.raw_frames.append(obs)
            if terminated or truncated:
                break
        self.last_raw = obs
        reward = self._compute_reward(info, terminated)
        return self._preprocess(obs), reward, terminated, truncated, info

    def render(self):
        return self.last_raw

    def close(self):
        self.env.close()


# ── Logging Callback ───────────────────────────────────────────────────────────
class LogCallback(BaseCallback):
    def __init__(self):
        super().__init__()
        self._recent_rewards = []

    def _on_step(self):
        for info in self.locals.get("infos", []):
            if "episode" in info:
                self._recent_rewards.append(info["episode"]["r"])
                if len(self._recent_rewards) > 20:
                    self._recent_rewards.pop(0)
        return True

    def _on_rollout_end(self):
        if self._recent_rewards:
            mean_r = np.mean(self._recent_rewards)
            infos  = self.locals.get("infos") or [{}]
            best   = max(infos, key=lambda i: i.get("x_pos", 0))
            x_pos  = best.get("x_pos", 0)
            world  = best.get("world", 1)
            stage  = best.get("stage", 1)
            print(f"Steps: {self.num_timesteps:>9,} | Mean Reward: {mean_r:>7.1f} | {world}-{stage} | x_pos: {x_pos:>4}")


# ── Training ───────────────────────────────────────────────────────────────────
def train():
    print(f"Training auf: {DEVICE}")
    print(f"Environments: {N_ENVS} parallel\n")

    def make_env():
        def _init():
            return Monitor(MarioEnv())
        return _init

    envs = DummyVecEnv([make_env() for _ in range(N_ENVS)])
    envs = VecFrameStack(envs, n_stack=4)
    envs = VecTransposeImage(envs)

    if os.path.exists(SAVE_FILE + ".zip"):
        print("Checkpoint geladen")
        model = PPO.load(SAVE_FILE, env=envs, device=DEVICE, tensorboard_log="./tensorboard_logs")
        model.ent_coef = 0.05  # mehr Exploration um lokales Optimum zu verlassen
        reset_num_timesteps = False
    else:
        model = PPO(
            "CnnPolicy",
            envs,
            learning_rate=1e-4,
            n_steps=512,
            batch_size=256,
            n_epochs=10,
            gamma=0.9,
            gae_lambda=1.0,
            clip_range=0.2,
            ent_coef=0.01,
            vf_coef=0.5,
            max_grad_norm=0.5,
            device=DEVICE,
            verbose=0,
            tensorboard_log="./tensorboard_logs",
        )
        reset_num_timesteps = True

    callback = LogCallback()
    remaining = TOTAL_STEPS - model.num_timesteps if not reset_num_timesteps else TOTAL_STEPS
    try:
        model.learn(
            total_timesteps=remaining,
            callback=callback,
            reset_num_timesteps=reset_num_timesteps,
        )
    except KeyboardInterrupt:
        print("\nGestoppt. Speichere...")
    finally:
        model.save(SAVE_FILE)
        print(f"Gespeichert: {SAVE_FILE}.zip")
        envs.close()


# ── Anschauen ──────────────────────────────────────────────────────────────────
def watch():
    if not os.path.exists(SAVE_FILE + ".zip"):
        print("Kein Checkpoint gefunden. Erst trainieren!")
        return

    env = DummyVecEnv([lambda: Monitor(MarioEnv())])
    env = VecFrameStack(env, n_stack=4)
    env = VecTransposeImage(env)

    model = PPO.load(SAVE_FILE, env=env, device=DEVICE)
    print(f"Modell geladen: {SAVE_FILE}.zip")

    pygame.init()
    screen = pygame.display.set_mode((512, 480))
    pygame.display.set_caption("SB3 PPO Agent")
    clock = pygame.time.Clock()

    obs       = env.reset()
    ep_reward = 0.0
    ep_steps  = 0
    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                env.close()
                return

        action, _ = model.predict(obs, deterministic=False)
        obs, rewards, dones, infos = env.step(action)
        ep_reward += rewards[0]
        ep_steps  += 1

        if ep_steps % 20 == 0:
            world = infos[0].get("world", 1)
            stage = infos[0].get("stage", 1)
            x_pos = infos[0].get("x_pos", 0)
            print(f"  Step {ep_steps:>4} | {world}-{stage} | x_pos: {x_pos:>4} | Reward: {ep_reward:>8.1f}")

        frames = env.get_attr("raw_frames")[0]
        for raw in frames:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    env.close()
                    return
            surface = pygame.surfarray.make_surface(raw.swapaxes(0, 1))
            surface = pygame.transform.scale(surface, (512, 480))
            screen.blit(surface, (0, 0))
            pygame.display.flip()
            clock.tick(60)

        if dones[0]:
            x_pos  = infos[0].get("x_pos", 0)
            world  = infos[0].get("world", 1)
            stage  = infos[0].get("stage", 1)
            flag   = infos[0].get("flag_get", False)
            suffix = " 🏁 FLAG!" if flag else ""
            print(f"Episode beendet | {world}-{stage} | x_pos: {x_pos} | Gesamt-Reward: {ep_reward:.1f}{suffix}")
            ep_reward = 0.0
            ep_steps  = 0


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--watch":
        watch()
    else:
        train()
