import warnings
warnings.filterwarnings("ignore")

import random
import pickle
import numpy as np

import pygame
from gym_super_mario_bros.smb_env import SuperMarioBrosEnv
from gym_super_mario_bros.actions import SIMPLE_MOVEMENT
from nes_py.wrappers import JoypadSpace
from custom_reward import CustomReward

NUM_ACTIONS  = 7
SAVE_FILE    = "q_tabelle.pkl"
MAX_SCHRITTE = 7_000_000   # Training stoppt automatisch hier
HEADLESS     = True  # True = kein Fenster, kein FPS-Cap → deutlich schneller
DEBUG_CROP  = True   # Rotes Rechteck zeigt das Danger-Window (nur wenn nicht HEADLESS)
FRAME_SKIP      = 4          # Jede Aktion wird N Frames gehalten
EPSILON_DECAY   = 0.999999

env = SuperMarioBrosEnv(rom_mode="vanilla")
env = JoypadSpace(env, SIMPLE_MOVEMENT)
env = CustomReward(env)

pygame.init()
if not HEADLESS:
    screen = pygame.display.set_mode((512, 480))
    pygame.display.set_caption("Mein Agent")

lernrate = 0.1
gamma = 0.99
epsilon = 1.0
clock = pygame.time.Clock()

# Danger-Window: feste Region rechts von Marios typischer Bildschirmposition.
# Bodenhöhe (Zeilen 170-220), 5-8 Tiles voraus (Spalten 100-220).
CROP_Y1, CROP_Y2 = 170, 220   # Bodenhöhe
CROP_X1, CROP_X2 = 100, 220   # Rechts von Marios Bildschirmposition
DANGER_W, DANGER_H = 4, 2     # 4×2 = 8 Bits → 256 mögliche Muster

obs, info = env.reset()
q_tabelle = {}
schritt = 0


def get_danger(obs):
    # Himmelfarbe dynamisch aus einer bekannten Himmelsregion samplen
    sky_color = obs[50, 10].astype(float)
    crop = obs[CROP_Y1:CROP_Y2, CROP_X1:CROP_X2]
    row_idx = np.linspace(0, crop.shape[0] - 1, DANGER_H, dtype=int)
    col_idx = np.linspace(0, crop.shape[1] - 1, DANGER_W, dtype=int)
    small = crop[np.ix_(row_idx, col_idx)].astype(float)
    dist = np.abs(small - sky_color).mean(axis=2)       # Abstand zur Himmelfarbe
    return tuple((dist > 30).astype(int).flatten())     # 1 = kein Himmel = Objekt


def get_state(obs, info):
    x_bucket = info["x_pos"] // 16   # ~200 Werte
    y_bucket = info["y_pos"] // 16   # ~5-10 Werte (79//16=4 Boden, steigt beim Springen)
    danger   = get_danger(obs)
    return (x_bucket, y_bucket, danger)


try:
    while schritt < MAX_SCHRITTE:
        schritt += 1
        if schritt % 5000 == 0:
            print(f"Schritt {schritt} | epsilon: {epsilon:.4f} | Q-Einträge: {len(q_tabelle)}")
            with open(SAVE_FILE, "wb") as f:
                pickle.dump({"q_tabelle": q_tabelle, "epsilon": epsilon, "schritt": schritt}, f)

        epsilon = max(0.1, epsilon * EPSILON_DECAY)

        state = get_state(obs, info)

        if random.random() > epsilon:
            aktion = max(range(NUM_ACTIONS), key=lambda a: q_tabelle.get((*state, a), 5.0))
        else:
            aktion = env.action_space.sample()

        obs, reward, terminated, truncated, info = env.step(aktion)
        for _ in range(FRAME_SKIP - 1):
            if terminated or truncated:
                break
            obs, r, terminated, truncated, info = env.step(aktion)
            reward += r
        next_state = get_state(obs, info)

        bester_naechster_q = max(q_tabelle.get((*next_state, a), 5.0) for a in range(NUM_ACTIONS))
        alter_q_wert = q_tabelle.get((*state, aktion), 5.0)
        q_tabelle[(*state, aktion)] = alter_q_wert + lernrate * (reward + gamma * bester_naechster_q - alter_q_wert)

        if not HEADLESS:
            pygame.event.pump()
            surface = pygame.surfarray.make_surface(obs.swapaxes(0, 1))
            surface = pygame.transform.scale(surface, (512, 480))
            screen.blit(surface, (0, 0))

            if DEBUG_CROP:
                scale_x = 512 / 256
                scale_y = 480 / 240
                rect = pygame.Rect(
                    CROP_X1 * scale_x, CROP_Y1 * scale_y,
                    (CROP_X2 - CROP_X1) * scale_x, (CROP_Y2 - CROP_Y1) * scale_y
                )
                pygame.draw.rect(screen, (255, 0, 0), rect, 2)

            pygame.display.flip()
            clock.tick(60)

        if terminated or truncated:
            obs, info = env.reset()

except KeyboardInterrupt:
    print(f"\nTraining gestoppt. Speichere Stand...")
    with open(SAVE_FILE, "wb") as f:
        pickle.dump({"q_tabelle": q_tabelle, "epsilon": epsilon, "schritt": schritt}, f)
    print(f"Gespeichert: Schritt {schritt}, epsilon {epsilon:.4f}, {len(q_tabelle)} Q-Einträge")
else:
    print(f"\n{MAX_SCHRITTE:,} Schritte erreicht! Speichere finalen Stand...")
    with open(SAVE_FILE, "wb") as f:
        pickle.dump({"q_tabelle": q_tabelle, "epsilon": epsilon, "schritt": schritt}, f)
    print(f"Gespeichert: Schritt {schritt}, epsilon {epsilon:.4f}, {len(q_tabelle)} Q-Einträge")

pygame.quit()
env.close()
