from gym_super_mario_bros.smb_env import SuperMarioBrosEnv
from nes_py.wrappers import JoypadSpace
from gym_super_mario_bros.actions import SIMPLE_MOVEMENT
import os
import sys
import numpy as np
import cv2
from collections import deque

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from custom_reward import CustomReward

# Phase 1: 
## To-Do 2: Schwarz Weiß
def to_grayscale(obs):
    gray = np.dot(obs[..., :3], [0.2989, 0.5870, 0.1140])
    return gray.astype(np.uint8)

## To-Do 3: Resizing
def resize_obs(obs, shape=(84, 84)):
    resized = cv2.resize(obs, shape, interpolation=cv2.INTER_AREA)
    return resized

## To-Do 4: Stacking
class FrameStack:
    def __init__(self, k=4):
        self.k = k
        self.frames = deque([], maxlen=k)

    def reset(self, obs):
        for _ in range(self.k):
            self.frames.append(obs)
        return np.stack(self.frames, axis=0)
    
    def step(self, obs):
        self.frames.append(obs)
        return np.stack(self.frames, axis=0)

def process_observation(obs):
    obs_gray = to_grayscale(obs)
    obs_small = resize_obs(obs_gray)
    return obs_small

def create_mario_env():
    env = SuperMarioBrosEnv(rom_mode="vanilla")
    env = JoypadSpace(env, SIMPLE_MOVEMENT)
    env = CustomReward(env)
    stacker = FrameStack(k=4)
    return env, stacker