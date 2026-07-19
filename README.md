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

## Tabular Q-Learning Agent (`agent.py`)

### Training starten

```bash
.venv/bin/python agent.py
```

**Mit oder ohne Fenster:** In `agent.py` ganz oben steht:

```python
HEADLESS = False  # Mit Spielfenster (Standard)
HEADLESS = True   # Ohne Fenster – 10–30× schneller, kein FPS-Cap
```

`False` → Spielfenster sichtbar. `True` → läuft unsichtbar im Hintergrund. Wert ändern, speichern, starten.

### State – was der Agent als Input bekommt

Der Agent fasst den Spielzustand in drei Werte zusammen:

| Komponente | Berechnung | Bedeutung | Wertebereich |
|---|---|---|---|
| `x_bucket` | `x_pos // 16` | Position im Level | ~0–200 |
| `y_bucket` | `y_pos // 16` | Höhe (Boden vs. Luft) | ~4–10 |
| `danger` | 4×2 binäres Raster | Objekte vor Mario | 256 Muster |

**Danger-Window:** Ein festes Bildausschnitt (Spalten 100–220, Zeilen 170–220) wird auf 4×2 Pixel runterskaliert. Jeder Pixel wird mit der Himmelsfarbe verglichen – weicht er ab, gilt er als Objekt (`1`), sonst als leer (`0`). Das ergibt ein 8-Bit-Tuple das Gegner, Röhren und Lücken codiert.

```
State-Key in der Q-Tabelle:
(x_bucket, y_bucket, (1,0,1,1,0,0,1,0), aktion)
              ↑             ↑
           Höhe        Danger-Tuple (8 Bit)
```

Praktischer Zustandsraum: ~200 × ~6 × ~100 ≈ **120.000 Zustände** (vs. 3.000 mit nur `x_pos`).

### Bekannte Grenzen und Lösungsansätze

**1. Fluch der Dimensionalität**

Jede neue State-Dimension multipliziert den Zustandsraum. Schon drei Dimensionen (x, y, danger) ergeben hunderttausende mögliche Zustände – von denen viele im Training nie besucht werden. Rohe Pixel als Input sind damit für tabular Q-Learning nicht praktikabel (2^64+ Zustände).

Lösungsansatz: State auf das Wesentliche reduzieren und Features stark diskretisieren, wie hier mit x_bucket, y_bucket und dem 8-Bit Danger-Window.

**2. Keine Generalisierung**

Jeder State-Key wird in der Tabelle völlig unabhängig behandelt. Ein Zustand der dem Agenten bekannt ist, hilft ihm nichts bei einem minimal anderen Zustand (z.B. ein Pixel Unterschied im Danger-Window). Der Agent muss jeden Zustand einzeln erlernen.

DQN löst das: Ein neuronales Netz kann über ähnliche Zustände generalisieren und gibt auch für nie gesehene States sinnvolle Q-Wert-Schätzungen.

**3. Exploration in unbekannten Bereichen**

Epsilon-Greedy steuert Exploration global. Sobald Epsilon niedrig ist, vertraut der Agent der Q-Tabelle – auch in Bereichen des Levels die er noch nie gesehen hat. Dort stehen aber nur Nullen, was dazu führt dass er bei unbekannten States immer Aktion 0 (NOOP) wählt und stehen bleibt.

Lösungsansatz – **Optimistic Initialization**: Q-Werte statt mit `0` mit einem hohen positiven Wert (z.B. `5.0`) initialisieren. Unbekannte Zustände wirken dadurch attraktiv → der Agent erkundet sie automatisch. Sobald er dort schlechte Rewards bekommt sinkt der Wert, und er lernt zu unterscheiden.

```python
# Statt:
q_tabelle.get((*state, a), 0)
# So:
q_tabelle.get((*state, a), 5.0)
```

**4. Dekorative Objekte als falsche Hindernisse**

Büsche und andere dekorative Elemente werden vom Danger-Window als Objekte erkannt (`1`), obwohl Mario durchlaufen kann. Der Agent lernt das über viele Episoden anhand des Rewards – es verlangsamt aber das Training.

**5. Skalierung auf mehrere Level**

Die Q-Tabelle wird mit zunehmender Level-Länge und -Komplexität zu groß um effizient zu lernen. Tabular Q-Learning eignet sich daher nur für sehr begrenzte, wiederholbare Umgebungen.

---

**Fazit:** Tabular Q-Learning ist für Super Mario Bros ein pädagogisch wertvolles Experiment, stößt aber schnell an strukturelle Grenzen. Für ernsthaftes Training sind DQN (konvolutionales Netz auf Pixel) oder PPO (Policy Gradient) die etablierten Ansätze.

### Ausgabe / gespeicherter Zustand

Die Q-Tabelle wird alle 5.000 Schritte in `q_tabelle.pkl` gespeichert:

```python
{
    "q_tabelle": {...},   # dict: (x_bucket, y_bucket, danger, aktion) → Q-Wert
    "epsilon":   0.42,    # aktueller Explorationsgrad
    "schritt":   50000    # Gesamtschritte
}
```

---

## Projektstruktur

```
.
├── agent.py          – Tabular Q-Learning Agent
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
