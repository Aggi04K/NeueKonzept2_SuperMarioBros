"""Super Mario Bros

Tastenbelegung:
    Pfeiltasten / WASD   – Bewegen (links, rechts, ducken, klettern)
    Leertaste            – Springen
    Shift                – Rennen / Feuerball schießen
    Leertaste + Shift    – Rennender Sprung / Feuerball beim Springen
    Enter / P            – Pause (Start)
    Tab                  – Select
    R                    – Neu starten
    ESC                  – Beenden
"""
import warnings
warnings.filterwarnings("ignore")

import pygame
from gym_super_mario_bros.smb_env import SuperMarioBrosEnv

# NES-Button-Bits (Reihenfolge aus nes-py: right=7 … A=0)
BTN_A      = 0b00000001   # Springen
BTN_B      = 0b00000010   # Rennen / Feuerball
BTN_SELECT = 0b00000100
BTN_START  = 0b00001000
BTN_UP     = 0b00010000
BTN_DOWN   = 0b00100000
BTN_LEFT   = 0b01000000
BTN_RIGHT  = 0b10000000

SCALE = 3
W = 256 * SCALE
H = 240 * SCALE
FPS = 60


def keys_to_action(keys) -> int:
    action = 0
    if keys[pygame.K_RIGHT] or keys[pygame.K_d]: action |= BTN_RIGHT
    if keys[pygame.K_LEFT]  or keys[pygame.K_a]: action |= BTN_LEFT
    if keys[pygame.K_DOWN]  or keys[pygame.K_s]: action |= BTN_DOWN
    if keys[pygame.K_UP]    or keys[pygame.K_w]: action |= BTN_UP
    if keys[pygame.K_SPACE]:                     action |= BTN_A
    if keys[pygame.K_LSHIFT] or keys[pygame.K_RSHIFT]: action |= BTN_B
    if keys[pygame.K_RETURN] or keys[pygame.K_p]:      action |= BTN_START
    if keys[pygame.K_TAB]:                       action |= BTN_SELECT
    return action


def play():
    env = SuperMarioBrosEnv(rom_mode="vanilla")

    pygame.init()
    screen = pygame.display.set_mode((W, H))
    pygame.display.set_caption("Super Mario Bros")
    clock = pygame.time.Clock()

    obs, _ = env.reset()
    running = True

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_r:
                    obs, _ = env.reset()

        if not running:
            break

        action = keys_to_action(pygame.key.get_pressed())
        obs, _, terminated, truncated, _ = env.step(action)

        if terminated or truncated:
            obs, _ = env.reset()

        surface = pygame.surfarray.make_surface(obs.swapaxes(0, 1))
        surface = pygame.transform.scale(surface, (W, H))
        screen.blit(surface, (0, 0))
        pygame.display.flip()
        clock.tick(FPS)

    pygame.quit()
    env.close()


if __name__ == "__main__":
    play()
