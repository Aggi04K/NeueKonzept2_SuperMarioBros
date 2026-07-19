import warnings
warnings.filterwarnings("ignore")

import argparse
import os
import time
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from env_wrappers import make_env, STATE_DIM
from agent import DQNAgent


CHECKPOINT_DIR = "checkpoints"
PLOT_PATH = "training_progress.png"


def get_device():
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"GPU gefunden: {torch.cuda.get_device_name(0)}")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
        print("Apple Silicon MPS gefunden")
    else:
        try:
            import torch_directml
            device = torch_directml.device()
            print("AMD GPU gefunden: DirectML aktiv")
        except Exception:
            device = torch.device("cpu")
            print("Kein GPU gefunden, nutze CPU")
    return device


def save_plot(rewards, mean_rewards, losses, path):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))

    ax1.plot(rewards, alpha=0.3, color="blue", label="Episode Reward")
    ax1.plot(mean_rewards, color="blue", linewidth=2, label="Avg (100 Ep.)")
    ax1.set_xlabel("Episode")
    ax1.set_ylabel("Total Reward")
    ax1.set_title("Training Fortschritt")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    if losses:
        ax2.plot(losses, alpha=0.5, color="red", linewidth=0.5)
        ax2.set_xlabel("Trainingsschritt")
        ax2.set_ylabel("Loss")
        ax2.set_title("Huber Loss")
        ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(path, dpi=100)
    plt.close()


def train(world=1, stage=1, skip=4, resume=False, render=False):
    device = get_device()
    env = make_env(world=world, stage=stage, skip=skip, render=render)

    n_actions = env.action_space.n

    agent = DQNAgent(
        input_dim=STATE_DIM,
        n_actions=n_actions,
        device=device,
    )

    checkpoint_path = os.path.join(CHECKPOINT_DIR, f"mario_{world}-{stage}_latest.pt")
    best_path       = os.path.join(CHECKPOINT_DIR, f"mario_{world}-{stage}_best.pt")

    start_episode = 0
    all_rewards   = []
    mean_rewards  = []
    all_losses    = []
    best_mean_reward = -np.inf

    if resume and os.path.exists(checkpoint_path):
        agent.load(checkpoint_path)
        stats_path = checkpoint_path.replace(".pt", "_stats.npy")
        if os.path.exists(stats_path):
            data = np.load(stats_path, allow_pickle=True).item()
            all_rewards      = data.get("rewards", [])
            mean_rewards     = data.get("mean_rewards", [])
            all_losses       = data.get("losses", [])
            best_mean_reward = data.get("best_mean", -np.inf)
            start_episode    = len(all_rewards)
        print(f"Weitertraining ab Episode {start_episode}")

    print(f"\nTraining: Welt {world}-{stage} | läuft bis Ctrl+C | "
          f"skip={skip} | {n_actions} Aktionen | State-Dim={STATE_DIM}")
    print(f"Device: {device}\n")

    start_time = time.time()
    total_steps = 0
    episode = start_episode

    try:
        while True:
            episode += 1
            state, _ = env.reset()
            total_reward = 0.0
            episode_losses = []
            steps = 0

            while True:
                action = agent.select_action(state)
                next_state, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated

                if render:
                    env.render()

                agent.store(state, action, reward, next_state, float(done))

                loss = agent.train_step()
                if loss is not None:
                    episode_losses.append(loss)
                    all_losses.append(loss)

                state = next_state
                total_reward += reward
                steps += 1
                total_steps += 1

                if total_steps % 5_000 == 0:
                    avg_loss = np.mean(episode_losses) if episode_losses else 0.0
                    x_pos = info.get("x_pos", 0)
                    print(
                        f"Step {total_steps:7d} | "
                        f"Ep {episode:5d} | "
                        f"Reward: {total_reward:7.1f} | "
                        f"ε: {agent.epsilon:.4f} | "
                        f"Loss: {avg_loss:.4f} | "
                        f"x: {x_pos:4d}"
                    )

                if done:
                    break

            all_rewards.append(total_reward)
            mean_reward = np.mean(all_rewards[-100:])
            mean_rewards.append(mean_reward)

            if mean_reward > best_mean_reward and len(all_rewards) >= 20:
                best_mean_reward = mean_reward
                agent.save(best_path)

            if episode % 500 == 0:
                agent.save(checkpoint_path)
                stats = {
                    "rewards":      all_rewards,
                    "mean_rewards": mean_rewards,
                    "losses":       all_losses,
                    "best_mean":    best_mean_reward,
                }
                np.save(checkpoint_path.replace(".pt", "_stats.npy"), stats)
                save_plot(all_rewards, mean_rewards, all_losses, PLOT_PATH)
                print(f"  -> Checkpoint gespeichert (Episode {episode})")

    except KeyboardInterrupt:
        print("\nTraining unterbrochen — speichere Checkpoint...")

    agent.save(checkpoint_path)
    stats = {
        "rewards":      all_rewards,
        "mean_rewards": mean_rewards,
        "losses":       all_losses,
        "best_mean":    best_mean_reward,
    }
    np.save(checkpoint_path.replace(".pt", "_stats.npy"), stats)
    save_plot(all_rewards, mean_rewards, all_losses, PLOT_PATH)
    print(f"Gespeichert: {checkpoint_path}")
    env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--world",    type=int, default=1)
    parser.add_argument("--stage",    type=int, default=1)
    parser.add_argument("--skip",     type=int, default=4, choices=[4, 8])
    parser.add_argument("--resume",   action="store_true")
    parser.add_argument("--render",   action="store_true")
    args = parser.parse_args()

    train(
        world=args.world,
        stage=args.stage,
        skip=args.skip,
        resume=args.resume,
        render=args.render,
    )
