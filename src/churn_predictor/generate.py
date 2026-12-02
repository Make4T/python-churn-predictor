"""Synthetic session telemetry for a co-op survival game.

The data is simulated, not collected from real players. Churn is not drawn as a
hidden label: each simulated player decides day by day whether to play, and that
decision depends on their engagement, how frustrated they are by deaths and
whether they play with friends. Churn is then *observed* from the resulting
session log, exactly as it would be with real telemetry.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

OBSERVATION_DAYS = 28
"""Days 0-13 are the feature window, days 14-27 decide the churn label."""

SESSION_COLUMNS = [
    "player_id",
    "session_id",
    "day",
    "duration_min",
    "deaths",
    "low_oxygen_events",
    "items_collected",
    "coop",
    "purchase",
]


@dataclass(frozen=True)
class SimulationConfig:
    players: int = 5000
    seed: int = 42
    days: int = OBSERVATION_DAYS


def _sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-x))


def simulate_sessions(config: SimulationConfig = SimulationConfig()) -> pd.DataFrame:
    """Return one row per played session, sorted by player and day."""
    if config.players <= 0:
        raise ValueError("players must be positive")
    rng = np.random.default_rng(config.seed)

    engagement = rng.normal(0.0, 1.0, config.players)
    skill = rng.normal(0.0, 1.0, config.players)
    social = rng.beta(2.0, 3.0, config.players)
    spender = rng.random(config.players) < 0.08

    rows: list[tuple] = []
    session_counter = 0
    for p in range(config.players):
        frustration = 0.0
        for day in range(config.days):
            # Interest fades over time; friends slow the fade, frustration speeds it up.
            logit = (
                -0.35
                + 1.1 * engagement[p]
                - 0.085 * day * (1.0 - 0.55 * social[p])
                - 0.9 * frustration
                + (0.35 if spender[p] else 0.0)
            )
            if rng.random() >= _sigmoid(logit):
                frustration *= 0.85  # a day off calms the player down
                continue

            sessions_today = 1 + rng.poisson(max(0.0, 0.4 + 0.3 * engagement[p]))
            for _ in range(sessions_today):
                duration = float(np.clip(rng.lognormal(3.2 + 0.25 * engagement[p], 0.45), 4, 240))
                coop = rng.random() < social[p]
                death_rate = 0.11 * np.exp(-0.55 * skill[p]) * (0.75 if coop else 1.0)
                deaths = int(rng.poisson(duration * death_rate / 10.0))
                low_oxygen = int(rng.poisson(duration / 25.0 * np.exp(-0.35 * skill[p])))
                items = int(rng.poisson(duration / 4.0))
                purchase = bool(spender[p] and rng.random() < 0.06)

                # Dying a lot per hour of play builds frustration.
                frustration = 0.8 * frustration + 0.2 * max(0.0, deaths / (duration / 60.0) - 2.0) / 3.0

                session_counter += 1
                rows.append(
                    (
                        f"p-{p + 1:05d}",
                        f"s-{session_counter:07d}",
                        day,
                        round(duration, 1),
                        deaths,
                        low_oxygen,
                        items,
                        coop,
                        purchase,
                    )
                )

    return pd.DataFrame(rows, columns=SESSION_COLUMNS)
