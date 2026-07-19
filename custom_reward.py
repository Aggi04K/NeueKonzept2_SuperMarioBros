"""Eigene Reward-Funktion für Super Mario Bros.

Dieser Wrapper legt sich um die Env und ersetzt die eingebaute Reward
durch eine eigene (belohnt zusätzlich Münzen, Score, Power-Ups, Flagge;
bestraft Tod, Zeit, Steckenbleiben).

VERWENDUNG:
    from custom_reward import CustomReward, RewardConfig
    env = SuperMarioBrosEnv(rom_mode="vanilla")
    env = JoypadSpace(env, SIMPLE_MOVEMENT)
    env = CustomReward(env)                 # Standard-Gewichte
    # oder: env = CustomReward(env, RewardConfig(coin_weight=20.0))
"""

from dataclasses import dataclass


@dataclass
class RewardConfig:
    """Alle Gewichte an einem Ort"""
    x_weight:       float = 1.0     # Belohnung pro Pixel Fortschritt nach rechts
    coin_weight:    float = 5.0     # pro neu gesammelter Münze
    score_weight:   float = 0.01    # pro Score-Punkt (Gegner, etc.)
    status_weight:  float = 10.0    # pro Power-Up-Stufe (small->tall->fireball)
    flag_bonus:     float = 50.0    # einmalig wenn Flagge erreicht
    death_penalty:  float = 25.0    # einmalig wenn Mario stirbt (wird abgezogen)
    time_penalty:   float = 0.1     # pro Schritt (wird abgezogen)
    stuck_penalty:  float = 1.0     # Strafe wenn Mario zu lange nicht vorankommt
    stuck_steps:    int   = 60      # nach so vielen Schritten ohne Fortschritt = "stuck"


_STATUS_RANK = {"small": 0, "tall": 1, "fireball": 2}


class CustomReward:

    def __init__(self, env, config: RewardConfig | None = None):
        self.env = env
        self.cfg = config or RewardConfig()
        self._reset_tracking(info=None)

    def __getattr__(self, name):
        return getattr(self.env, name)

    def _reset_tracking(self, info):
        self._last_x      = info.get("x_pos", 0) if info else 0
        self._last_score  = info.get("score", 0) if info else 0
        self._last_coins  = info.get("coins", 0) if info else 0
        self._last_status = info.get("status", "small") if info else "small"
        self._max_x       = self._last_x
        self._stuck_count = 0

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._reset_tracking(info)
        return obs, info

    def step(self, action):
        obs, _builtin_reward, terminated, truncated, info = self.env.step(action)
        done = terminated or truncated
        reward = self._compute_reward(info, done)
        return obs, reward, terminated, truncated, info

    def _compute_reward(self, info, done):
        cfg = self.cfg
        reward = 0.0

        x = info.get("x_pos", self._last_x)

        # 1. Fortschritt nach rechts
        dx = x - self._last_x
        if -20 <= dx <= 20:
            reward += dx * cfg.x_weight
        self._last_x = x

        # 2. Münzen
        dcoins = info.get("coins", 0) - self._last_coins
        if dcoins > 0:
            reward += dcoins * cfg.coin_weight
        self._last_coins = info.get("coins", 0)

        # 3. Score
        dscore = info.get("score", 0) - self._last_score
        if dscore > 0:
            reward += dscore * cfg.score_weight
        self._last_score = info.get("score", 0)

        # 4. Power-Up-Wechsel
        rank_now  = _STATUS_RANK.get(info.get("status", "small"), 0)
        rank_last = _STATUS_RANK.get(self._last_status, 0)
        reward += (rank_now - rank_last) * cfg.status_weight
        self._last_status = info.get("status", "small")

        # 5. Flagge
        if info.get("flag_get", False):
            reward += cfg.flag_bonus

        # 6. Tod
        if done and not info.get("flag_get", False):
            reward -= cfg.death_penalty

        # 7. Zeitstrafe pro Schritt
        reward -= cfg.time_penalty

        # 8. Anti-Stuck
        if x > self._max_x:
            self._max_x = x
            self._stuck_count = 0
        else:
            self._stuck_count += 1
            if self._stuck_count >= cfg.stuck_steps:
                reward -= cfg.stuck_penalty

        return reward
