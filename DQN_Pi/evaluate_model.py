import argparse
import csv
import os
import time
from pathlib import Path

import numpy as np
import torch

from agent import MarioAgent
from env_setup import create_mario_env, process_observation


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate trained Mario model and export per-run metrics as CSV."
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Path to .pth model checkpoint",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=100,
        help="Number of evaluation runs (default: 100)",
    )
    parser.add_argument(
        "--epsilon",
        type=float,
        default=0.1,
        help="Exploration rate during evaluation (default: 0.1)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="evaluation_results.csv",
        help="CSV output path (default: evaluation_results.csv)",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=1000,
        help="Print a progress line every N steps during each episode (default: 1000)",
    )
    parser.add_argument(
        "--max-episode-steps",
        type=int,
        default=0,
        help="Optional hard limit per episode; 0 disables the limit (default: 0)",
    )
    return parser.parse_args()


def build_agent(model_path: str, action_dim: int):
    agent = MarioAgent(4, action_dim)
    state_dict = torch.load(model_path, map_location=agent.device)
    agent.net.load_state_dict(state_dict)
    agent.net.eval()
    return agent


def select_action(agent, state, epsilon: float):
    if np.random.rand() < epsilon:
        return np.random.randint(0, agent.action_dim)

    state_tensor = torch.FloatTensor(state).unsqueeze(0).to(agent.device)
    with torch.inference_mode():
        action_values = agent.net(state_tensor)
    return torch.argmax(action_values, dim=1).item()


def infer_start_lives(reset_info: dict):
    life = reset_info.get("life")
    if isinstance(life, (int, np.integer)) and life > 0:
        return int(life) + 1
    return 3


def detect_stage_change(previous_info: dict, current_info: dict):
    return (
        previous_info.get("world"),
        previous_info.get("stage"),
    ) != (
        current_info.get("world"),
        current_info.get("stage"),
    )


def evaluate_single_run(env, stacker, agent, epsilon: float, run_index: int, progress_every: int, max_episode_steps: int):
    obs, info = env.reset()
    start_lives = infer_start_lives(info)

    processed_obs = process_observation(obs)
    state = stacker.reset(processed_obs)

    lives_left = start_lives
    cumulative_x_distance = 0.0
    cumulative_reward = 0.0
    cumulative_steps = 0
    level_count = 1
    last_x = info.get("x_pos", 0)
    last_stage_info = {"world": info.get("world"), "stage": info.get("stage")}
    start_time = time.perf_counter()

    while True:
        action = select_action(agent, state, epsilon)

        next_obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

        if detect_stage_change(last_stage_info, info):
            last_x = info.get("x_pos", 0)
            last_stage_info = {"world": info.get("world"), "stage": info.get("stage")}

        x_now = info.get("x_pos", 0)
        dx = x_now - last_x
        if 0 <= dx <= 80:
            cumulative_x_distance += float(dx)
        last_x = x_now

        cumulative_reward += float(reward)
        cumulative_steps += 1

        if progress_every > 0 and cumulative_steps % progress_every == 0:
            elapsed = time.perf_counter() - start_time
            print(
                f"  Run {run_index}: step={cumulative_steps} x={cumulative_x_distance:.1f} "
                f"lives={lives_left} level={level_count} seconds={elapsed:.1f}",
                flush=True,
            )

        if max_episode_steps > 0 and cumulative_steps >= max_episode_steps:
            break

        processed_next_obs = process_observation(next_obs)
        state = stacker.step(processed_next_obs)

        if not done:
            continue

        flag_get = bool(info.get("flag_get", False))
        if flag_get:
            level_count += 1

        life_value = info.get("life")
        if isinstance(life_value, (int, np.integer)):
            lives_left = int(life_value)
        else:
            lives_left -= 1

        if lives_left <= 0:
            break

        obs, info = env.reset()
        processed_obs = process_observation(obs)
        state = stacker.reset(processed_obs)
        last_x = info.get("x_pos", 0)
        last_stage_info = {"world": info.get("world"), "stage": info.get("stage")}

    duration_seconds = time.perf_counter() - start_time
    run_data = {
        "episode": run_index,
        "cumulative_x_distance": round(cumulative_x_distance, 3),
        "cumulative_steps": cumulative_steps,
        "cumulative_seconds": round(duration_seconds, 3),
        "levels_reached": level_count,
        "total_reward": round(cumulative_reward, 3),
        "epsilon": epsilon,
    }
    return run_data


def write_csv(rows, output_path: str):
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "episode",
        "cumulative_x_distance",
        "cumulative_steps",
        "cumulative_seconds",
        "levels_reached",
        "total_reward",
        "epsilon",
    ]

    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    args = parse_args()
    model_path = os.path.abspath(args.model)
    output_path = os.path.abspath(args.output)

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model checkpoint not found: {model_path}")

    env, stacker = create_mario_env()
    action_dim = env.action_space.n
    agent = build_agent(model_path, action_dim)

    epsilon = max(0.0, min(1.0, float(args.epsilon)))
    agent.exploration_rate = 0.0

    rows = []
    for episode in range(1, args.episodes + 1):
        run_data = evaluate_single_run(
            env,
            stacker,
            agent,
            epsilon,
            episode,
            max(0, int(args.progress_every)),
            max(0, int(args.max_episode_steps)),
        )
        rows.append(run_data)
        print(
            f"Episode {episode}/{args.episodes} | "
            f"X_kumulativ={run_data['cumulative_x_distance']} | "
            f"Schritte={run_data['cumulative_steps']} | "
            f"Level={run_data['levels_reached']} | "
            f"Dauer_s={run_data['cumulative_seconds']}",
            flush=True,
        )

    write_csv(rows, output_path)
    env.close()

    print(f"CSV gespeichert: {output_path}")


if __name__ == "__main__":
    main()