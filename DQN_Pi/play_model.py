from env_setup import create_mario_env, process_observation
from agent import MarioAgent
from memory import ReplayBuffer
import torch
import os

env, stacker = create_mario_env()
action_dim = env.action_space.n
agent = MarioAgent(4, action_dim)

agent.net.load_state_dict(torch.load("models/mario_model_step_7000000.pth"))

agent.net.eval()

agent.exploration_rate = 0.0

obs, info = env.reset()

processed_obs = process_observation(obs)
state = stacker.reset(processed_obs)

done = False

while not done:
    action = agent.act(state)
    next_obs, reward, terminated, truncated, info = env.step(action)

    done = terminated or truncated
    processed_next_obs = process_observation(next_obs)

    next_state = stacker.step(processed_next_obs)


    state = next_state
    
    import cv2
    img_bgr = cv2.cvtColor(next_obs, cv2.COLOR_RGB2BGR)
    cv2.imshow("Super Mario RL (Play Mode)", img_bgr)
    cv2.waitKey(1)

    import time
    time.sleep(0.01)

env.close()
cv2.destroyAllWindows()