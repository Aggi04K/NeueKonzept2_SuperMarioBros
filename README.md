# Super Mario Bros – Reinforcement Learning (DHBW Projekt)

Basis-Setup für das RL-Projekt. Enthält das lauffähige Super-Mario-Environment und einen spielbaren Modus zum Kennenlernen des Spiels.

Das Training, der Algorithmus und die Reward-Struktur werden von jedem Teammitglied selbst implementiert.

---

## Voraussetzungen

- Python 3.11 oder höher
- macOS (Apple Silicon und Intel unterstützt)

---

## Setup

```bash
# 1. Repository klonen und in den Ordner wechseln
git clone <repo-url>
cd <projektordner>

# 2. Virtual Environment erstellen
python3 -m venv .venv

# 3. Abhängigkeiten installieren
.venv/bin/pip install -r requirements.txt
```

---

## Spiel starten

```bash
.venv/bin/python play.py
```

---

## Steuerung

| Taste | Funktion |
|---|---|
| `→` / `D` | nach rechts |
| `←` / `A` | nach links |
| `↓` / `S` | ducken |
| `↑` / `W` | klettern (Ranken) |
| `Leertaste` | springen |
| `Shift` | rennen / Feuerball schießen |
| `Leertaste` + `Shift` | rennender Sprung |
| `Enter` / `P` | Pause |
| `Tab` | Select |
| `R` | neu starten |
| `ESC` | beenden |

---

## Das Environment – verfügbare Daten

Das ist das Herzstück für das eigene Training. Das Environment liefert nach jedem Schritt folgende Informationen:

### Observation (was der Agent "sieht")

Ein RGB-Pixel-Frame des aktuellen Spielzustands mit der Form `(240, 256, 3)` – Höhe × Breite × RGB.

### Reward

Ein `float`-Wert nach jedem Schritt – was genau belohnt oder bestraft wird, ist Teil eurer Implementierung.

### Info-Dictionary

```python
info = {
    'x_pos':     47,    # horizontale Position (0 – 3161, Flagge = 3161)
    'y_pos':     79,    # vertikale Position
    'score':    300,    # Spielstand
    'coins':      0,    # gesammelte Münzen
    'time':     396,    # verbleibende Zeit (startet bei 400)
    'world':      1,    # Welt (1–8)
    'stage':      1,    # Level (1–4)
    'life':       2,    # verbleibende Leben
    'status': 'small',  # 'small' | 'tall' | 'fireball'
    'flag_get': False,  # True wenn Mario die Flagge erreicht hat
}
```

### Aktionen

Es gibt zwei vordefinierte Aktionssets – welches ihr verwendet ist Teil eurer Implementierungsentscheidung:

**SIMPLE_MOVEMENT** – 7 Aktionen (kleinerer Aktionsraum, einfacher zu lernen)

| Index | Aktion |
|---|---|
| 0 | NOOP |
| 1 | rechts |
| 2 | rechts + springen |
| 3 | rechts + rennen |
| 4 | rechts + rennen + springen |
| 5 | springen |
| 6 | links |

**COMPLEX_MOVEMENT** – 12 Aktionen (inkl. links+springen, ducken, etc.)

```python
from gym_super_mario_bros.actions import SIMPLE_MOVEMENT, COMPLEX_MOVEMENT
env = JoypadSpace(env, SIMPLE_MOVEMENT)   # oder COMPLEX_MOVEMENT
```

### Environment selbst nutzen

So interagiert ihr in eurem Trainingscode mit dem Spiel – kein Fenster, nur Daten:

```python
import warnings
warnings.filterwarnings("ignore")

from gym_super_mario_bros.smb_env import SuperMarioBrosEnv
from gym_super_mario_bros.actions import SIMPLE_MOVEMENT
from nes_py.wrappers import JoypadSpace

# Spiel starten (kein Fenster – läuft im Hintergrund)
env = SuperMarioBrosEnv(rom_mode="vanilla")
env = JoypadSpace(env, SIMPLE_MOVEMENT)

# Neue Episode starten → erstes Bild + Spielinfos
obs, info = env.reset()

for _ in range(100):
    # Hier kommt später euer Modell rein:
    action = env.action_space.sample()  # noch zufällig
    # action = mein_modell.predict(obs) # ← euer Agent

    # Aktion ausführen → Spiel läuft einen Schritt weiter
    obs, reward, terminated, truncated, info = env.step(action)
    # obs        – neues Bild (240×256×3 Pixel)
    # reward     – Belohnung/Strafe für diese Aktion (euer Design)
    # terminated – True wenn Mario stirbt oder Flagge erreicht
    # truncated  – True wenn die Zeit abläuft
    # info       – Spielinfos: x_pos, score, coins, lives, ...

    if terminated or truncated:
        obs, info = env.reset()  # Episode neu starten

env.close()
```

---

## Projektstruktur

```
.
├── play.py           – Spiel manuell spielen (Pygame-Fenster mit Stats)
├── requirements.txt  – Python-Abhängigkeiten
└── README.md
```

---

## Tech-Stack

| Komponente | Tool |
|---|---|
| Sprache | Python 3.11+ |
| Spiel / Environment | gym-super-mario-bros + nes-py |
| Spielen (manuell) | Pygame |
| ML-Framework (empfohlen) | PyTorch |
