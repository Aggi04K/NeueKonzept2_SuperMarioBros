import warnings
warnings.filterwarnings("ignore")

import argparse
import csv
import numpy as np
import torch

from env_wrappers import make_env, STATE_DIM
from agent import DQNAgent


def evaluate(model_path, n_episodes=100, output_csv="ergebnisse.csv"):
    device = torch.device("cpu")
    env = make_env(world=1, stage=1, skip=4)

    agent = DQNAgent(input_dim=STATE_DIM, n_actions=env.action_space.n, device=device)
    agent.load(model_path)
    agent.epsilon     = 0.1   # fest auf 0.1
    agent.epsilon_end = 0.1   # kein weiterer Decay

    print(f"\nEvaluation: {model_path}")
    print(f"Episoden: {n_episodes} | ε: {agent.epsilon} | skip: 4\n")

    results = []

    for ep in range(n_episodes):
        state, info = env.reset()

        cumulative_x    = 0
        cumulative_time = 0.0

        prev_life          = info.get("life", 2)
        max_x_this_life    = info.get("x_pos", 0)
        time_at_life_start = 400.0

        while True:
            action = agent.select_action(state)
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            current_life = info.get("life", 0)
            current_x    = info.get("x_pos", 0)
            current_time = info.get("time", 0)

            max_x_this_life = max(max_x_this_life, current_x)

            if current_life < prev_life or done:
                time_used        = time_at_life_start - current_time
                cumulative_x    += max_x_this_life
                cumulative_time += max(0.0, time_used)

                # nächstes Leben vorbereiten
                prev_life          = current_life
                max_x_this_life    = 0
                time_at_life_start = 400.0

            state = next_state

            if done:
                break

        results.append({
            "episode":         ep + 1,
            "kumulative_x":    cumulative_x,
            "kumulative_zeit": round(cumulative_time, 1),
        })

        print(f"Ep {ep+1:3d} | x: {cumulative_x:6d} | Zeit: {cumulative_time:6.1f}s")

    xs     = [r["kumulative_x"]    for r in results]
    zeiten = [r["kumulative_zeit"] for r in results]
    print(f"\n--- Zusammenfassung ---")
    print(f"Ø x-Strecke:  {np.mean(xs):7.1f}  (max: {max(xs)})")
    print(f"Ø Spieldauer: {np.mean(zeiten):7.1f}s (max: {max(zeiten)}s)")

    with open(output_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["episode", "kumulative_x", "kumulative_zeit"])
        writer.writeheader()
        writer.writerows(results)

    print(f"\nCSV gespeichert: {output_csv}")
    env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",    type=str, default="checkpoints/mario_1-1_best.pt")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--out",      type=str, default="ergebnisse.csv")
    args = parser.parse_args()

    evaluate(
        model_path=args.model,
        n_episodes=args.episodes,
        output_csv=args.out,
    )
