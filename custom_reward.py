

from dataclasses import dataclass


@dataclass
class RewardConfig:
    x_weight:       float = 1.0
    coin_weight:    float = 5.0
    score_weight:   float = 0.01
    status_weight:  float = 10.0
    flag_bonus:     float = 50.0
    death_penalty:  float = 25.0
    time_penalty:   float = 0.1
    stuck_penalty:  float = 1.0
    stuck_steps:    int   = 60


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
        obs = self.env.reset(**kwargs)
        self._reset_tracking(info=None)
        return obs

    def step(self, action):
        obs, _builtin_reward, done, info = self.env.step(action)
        reward = self._compute_reward(info, done)
        return obs, reward, done, info

    def _compute_reward(self, info, done):
        cfg = self.cfg
        reward = 0.0

        x = info.get("x_pos", self._last_x)

        dx = x - self._last_x
        if -20 <= dx <= 20:
            reward += dx * cfg.x_weight
        self._last_x = x

        dcoins = info.get("coins", 0) - self._last_coins
        if dcoins > 0:
            reward += dcoins * cfg.coin_weight
        self._last_coins = info.get("coins", 0)

        dscore = info.get("score", 0) - self._last_score
        if dscore > 0:
            reward += dscore * cfg.score_weight
        self._last_score = info.get("score", 0)

        rank_now  = _STATUS_RANK.get(info.get("status", "small"), 0)
        rank_last = _STATUS_RANK.get(self._last_status, 0)
        reward += (rank_now - rank_last) * cfg.status_weight
        self._last_status = info.get("status", "small")

        if info.get("flag_get", False):
            reward += cfg.flag_bonus

        if done and not info.get("flag_get", False):
            reward -= cfg.death_penalty

        reward -= cfg.time_penalty

        if x > self._max_x:
            self._max_x = x
            self._stuck_count = 0
        else:
            self._stuck_count += 1
            if self._stuck_count >= cfg.stuck_steps:
                reward -= cfg.stuck_penalty

        return reward
