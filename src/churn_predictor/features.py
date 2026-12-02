"""Turn a session log into one feature row per player.

Only sessions from the feature window (days 0-13) are used for features. The
label comes from the label window (days 14-27). Keeping the two windows apart
is what prevents label leakage; ``tests/test_features.py`` checks it.
"""

from __future__ import annotations

import pandas as pd

from .generate import SESSION_COLUMNS

FEATURE_WINDOW_DAYS = 14
LABEL_WINDOW_DAYS = 14

FEATURES = [
    "sessions",
    "active_days",
    "total_minutes",
    "avg_session_minutes",
    "deaths_per_hour",
    "low_oxygen_per_session",
    "items_per_minute",
    "coop_share",
    "days_since_last_session",
    "activity_trend",
    "has_purchase",
]


def validate_sessions(sessions: pd.DataFrame) -> None:
    """Fail early with a readable message when the input does not look like a session log."""
    missing = [c for c in SESSION_COLUMNS if c not in sessions.columns]
    if missing:
        raise ValueError(f"session log is missing columns: {', '.join(missing)}")
    if (sessions["duration_min"] <= 0).any():
        raise ValueError("duration_min must be positive")
    if (sessions["day"] < 0).any():
        raise ValueError("day must be zero or positive")
    for column in ("deaths", "low_oxygen_events", "items_collected"):
        if (sessions[column] < 0).any():
            raise ValueError(f"{column} must not be negative")


def build_features(sessions: pd.DataFrame) -> pd.DataFrame:
    """Feature table indexed by player_id, for players with at least one session in the feature window."""
    validate_sessions(sessions)
    window = sessions[sessions["day"] < FEATURE_WINDOW_DAYS]
    grouped = window.groupby("player_id")

    first_week = window[window["day"] < 7].groupby("player_id").size()
    second_week = window[window["day"] >= 7].groupby("player_id").size()

    features = pd.DataFrame(
        {
            "sessions": grouped.size(),
            "active_days": grouped["day"].nunique(),
            "total_minutes": grouped["duration_min"].sum(),
            "deaths": grouped["deaths"].sum(),
            "low_oxygen": grouped["low_oxygen_events"].sum(),
            "items": grouped["items_collected"].sum(),
            "coop_share": grouped["coop"].mean(),
            "last_day": grouped["day"].max(),
            "has_purchase": grouped["purchase"].any().astype(int),
        }
    )
    features["avg_session_minutes"] = features["total_minutes"] / features["sessions"]
    features["deaths_per_hour"] = features["deaths"] / (features["total_minutes"] / 60.0)
    features["low_oxygen_per_session"] = features["low_oxygen"] / features["sessions"]
    features["items_per_minute"] = features["items"] / features["total_minutes"]
    features["days_since_last_session"] = (FEATURE_WINDOW_DAYS - 1) - features["last_day"]
    # (second week + 1) / (first week + 1): below 1 means the player is slowing down.
    week1 = first_week.reindex(features.index, fill_value=0)
    week2 = second_week.reindex(features.index, fill_value=0)
    features["activity_trend"] = (week2 + 1) / (week1 + 1)

    return features[FEATURES].sort_index()


def build_labels(sessions: pd.DataFrame, players: pd.Index) -> pd.Series:
    """1 = churned (no session in the label window), 0 = retained."""
    end = FEATURE_WINDOW_DAYS + LABEL_WINDOW_DAYS
    label_window = sessions[(sessions["day"] >= FEATURE_WINDOW_DAYS) & (sessions["day"] < end)]
    retained = set(label_window["player_id"].unique())
    return pd.Series([0 if p in retained else 1 for p in players], index=players, name="churned")


def build_dataset(sessions: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    features = build_features(sessions)
    return features, build_labels(sessions, features.index)
