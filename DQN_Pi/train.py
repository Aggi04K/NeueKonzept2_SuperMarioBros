from env_setup import create_mario_env, process_observation
from agent import MarioAgent
from memory import ReplayBuffer
import torch
import os

def train(): 
    env, stacker = create_mario_env()
    action_dim = env.action_space.n

    agent = MarioAgent(4, action_dim)

    memory = ReplayBuffer(10000)

    max_steps = 7_000_000

    os.makedirs("models", exist_ok=True)

    global_step = 0
    episode = 0

    while global_step < max_steps:
        obs, info = env.reset()
        processed_obs = process_observation(obs)
        state = stacker.reset(processed_obs)
        done = False
        total_reward = 0
        step_count = 0
        episode += 1

        while not done and global_step < max_steps:
            action = agent.act(state)
            next_obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            processed_next_obs = process_observation(next_obs)
            next_state = stacker.step(processed_next_obs)

            memory.push(state, action, reward, next_state, done)

            if global_step % 4 == 0:
                batch_size = 32
                agent.learn(memory, batch_size)

            if global_step % 1000 == 0:
                agent.synch_target_network()

            state = next_state
            total_reward += reward
            step_count += 1
            global_step += 1

        print(f"Episode {episode} beendet! Schritte: {step_count}, Punkte gesammelt: {total_reward}, Gesamtsteps: {global_step}")

        torch.save(agent.net.state_dict(), f"models/mario_model_step_{global_step}.pth")


def test_setup():
    # 1. Spiel und Stacker holen
    env, stacker = create_mario_env()

    # 2. Spiel starten
    obs, _ = env.reset()
    
    # 3. Das erste Bild durch die Pipeline schicken
    processed_obs = process_observation(obs)
    
    # 4. In den Stacker packen
    state = stacker.reset(processed_obs)

    # 5. Überprüfen, was rauskommt
    print({state.shape})
    print(f"Es ist ein 3D-Block aus {state.shape[0]} Bildern der Größe {state.shape[1]}x{state.shape[2]} Pixeln.")

    env.close()

if __name__ == "__main__":
    train()