"""Schaut dem trainierten Agenten beim Spielen zu.

Lädt die gespeicherte Q-Tabelle und lässt den Agenten greedy spielen
(epsilon=0, kein Zufall – reines Exploitation).

Steuerung:
    ESC / Fenster schließen  – Beenden
    R                        – Episode neu starten
"""
import warnings
warnings.filterwarnings("ignore")

import pickle
import sys
import random
import numpy as np
import pygame

from gym_super_mario_bros.smb_env import SuperMarioBrosEnv
from gym_super_mario_bros.actions import SIMPLE_MOVEMENT
from nes_py.wrappers import JoypadSpace

SAVE_FILE   = "q_tabelle.pkl"
NUM_ACTIONS = 7
EPSILON     = 0.1
SCALE       = 3
FPS         = 60

CROP_Y1, CROP_Y2 = 170, 220
CROP_X1, CROP_X2 = 100, 220
DANGER_W, DANGER_H = 4, 2


def get_danger(obs):
    sky_color = obs[50, 10].astype(float)
    crop = obs[CROP_Y1:CROP_Y2, CROP_X1:CROP_X2]
    row_idx = np.linspace(0, crop.shape[0] - 1, DANGER_H, dtype=int)
    col_idx = np.linspace(0, crop.shape[1] - 1, DANGER_W, dtype=int)
    small = crop[np.ix_(row_idx, col_idx)].astype(float)
    dist = np.abs(small - sky_color).mean(axis=2)
    return tuple((dist > 30).astype(int).flatten())


def get_state(obs, info):
    x_bucket = info["x_pos"] // 16
    y_bucket = info["y_pos"] // 16
    danger   = get_danger(obs)
    return (x_bucket, y_bucket, danger)


def main():
    try:
        with open(SAVE_FILE, "rb") as f:
            daten = pickle.load(f)
    except FileNotFoundError:
        print(f"Fehler: '{SAVE_FILE}' nicht gefunden. Zuerst training starten.")
        sys.exit(1)

    q_tabelle = daten["q_tabelle"]
    print(f"Q-Tabelle geladen: {len(q_tabelle)} Einträge, "
          f"trainiert bis Schritt {daten['schritt']:,}")

    env = SuperMarioBrosEnv(rom_mode="vanilla")
    env = JoypadSpace(env, SIMPLE_MOVEMENT)

    pygame.init()
    W, H = 256 * SCALE, 240 * SCALE
    screen = pygame.display.set_mode((W, H))
    pygame.display.set_caption("Mario – trainierter Agent")
    clock = pygame.time.Clock()

    obs, info = env.reset()
    episode = 1
    schritt = 0
    print(f"Episode {episode} startet …")

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_r:
                    obs, info = env.reset()
                    episode += 1
                    schritt = 0
                    print(f"Episode {episode} startet …")

        if not running:
            break

        state  = get_state(obs, info)
        if random.random() < EPSILON:
            aktion = env.action_space.sample()
        else:
            aktion = max(range(NUM_ACTIONS), key=lambda a: q_tabelle.get((*state, a), 0.0))

        obs, _, terminated, truncated, info = env.step(aktion)
        schritt += 1

        surface = pygame.surfarray.make_surface(obs.swapaxes(0, 1))
        surface = pygame.transform.scale(surface, (W, H))
        screen.blit(surface, (0, 0))
        pygame.display.flip()
        clock.tick(FPS)

        if terminated or truncated:
            print(f"Episode {episode} beendet nach {schritt} Schritten "
                  f"| x_pos: {info.get('x_pos', '?')}")
            obs, info = env.reset()
            episode += 1
            schritt = 0
            print(f"Episode {episode} startet …")

    pygame.quit()
    env.close()


if __name__ == "__main__":
    main()
