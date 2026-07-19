import warnings
warnings.filterwarnings("ignore")

import random
import pickle

import pygame
from gym_super_mario_bros.smb_env import SuperMarioBrosEnv
from gym_super_mario_bros.actions import SIMPLE_MOVEMENT
from nes_py.wrappers import JoypadSpace
from custom_reward import CustomReward

NUM_ACTIONS  = 7
SAVE_FILE    = "q_tabelle.pkl"
MAX_SCHRITTE = 7_000_000
HEADLESS     = True
FRAME_SKIP   = 4
EPSILON_DECAY = 0.999999

env = SuperMarioBrosEnv(rom_mode="vanilla")
env = JoypadSpace(env, SIMPLE_MOVEMENT)
env = CustomReward(env)

pygame.init()
if not HEADLESS:
    screen = pygame.display.set_mode((512, 480))
    pygame.display.set_caption("Mein Agent")

lernrate = 0.1
gamma    = 0.99  # wie viel weniger ist das q der nächsten Aktion Wert
epsilon  = 1     # in wie viel Prozent der Fälle wird eine zufällige Aktion ausgeführt
clock    = pygame.time.Clock()

obs, info = env.reset()
q_tabelle = {}
schritt   = 0

try:
    while schritt < MAX_SCHRITTE:
        schritt += 1
        if schritt % 5000 == 0:
            print(f"Schritt {schritt} | epsilon: {epsilon:.4f} | Q-Einträge: {len(q_tabelle)}")
            with open(SAVE_FILE, "wb") as f:
                pickle.dump({"q_tabelle": q_tabelle, "epsilon": epsilon, "schritt": schritt}, f)

        if not HEADLESS:
            pygame.event.pump()

        epsilon = max(0.1, epsilon * EPSILON_DECAY)

        x_pos_fuer_q = info["x_pos"]

        if random.random() > epsilon:
            aktion = max(range(NUM_ACTIONS), key=lambda a: q_tabelle.get((x_pos_fuer_q, a), 0))
        else:
            aktion = env.action_space.sample()

        obs, reward, terminated, truncated, info = env.step(aktion)
        for _ in range(FRAME_SKIP - 1):
            if terminated or truncated:
                break
            obs, r, terminated, truncated, info = env.step(aktion)
            reward += r

        bester_naechster_q = max(q_tabelle.get((info["x_pos"], a), 0) for a in range(NUM_ACTIONS))
        alter_q_wert = q_tabelle.get((x_pos_fuer_q, aktion), 0)
        q_tabelle[(x_pos_fuer_q, aktion)] = alter_q_wert + lernrate * (reward + gamma * bester_naechster_q - alter_q_wert)  # update des q-wertes

        if not HEADLESS:
            surface = pygame.surfarray.make_surface(obs.swapaxes(0, 1))
            surface = pygame.transform.scale(surface, (512, 480))
            screen.blit(surface, (0, 0))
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
