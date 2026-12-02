import pandas as pd
import pytest

from churn_predictor.features import FEATURES, build_dataset, build_features, build_labels


def session(player, day, duration=30.0, deaths=0, oxygen=0, items=6, coop=False, purchase=False, sid=None):
    return {
        "player_id": player,
        "session_id": sid or f"{player}-{day}-{duration}",
        "day": day,
        "duration_min": duration,
        "deaths": deaths,
        "low_oxygen_events": oxygen,
        "items_collected": items,
        "coop": coop,
        "purchase": purchase,
    }


@pytest.fixture
def log():
    return pd.DataFrame(
        [
            session("a", 0, 60, deaths=3, oxygen=2, items=12, coop=True),
            session("a", 0, 30, deaths=0, oxygen=0, items=6),
            session("a", 9, 30, deaths=1, oxygen=1, items=6, purchase=True),
            session("a", 20, 30),  # label window: a is retained
            session("b", 2, 45, deaths=6),
        ]
    )


def test_feature_values_are_computed_from_the_feature_window(log):
    f = build_features(log)
    a = f.loc["a"]
    assert list(f.columns) == FEATURES
    assert a["sessions"] == 3
    assert a["active_days"] == 2
    assert a["total_minutes"] == 120
    assert a["avg_session_minutes"] == 40
    assert a["deaths_per_hour"] == pytest.approx(4 / 2)
    assert a["coop_share"] == pytest.approx(1 / 3)
    assert a["days_since_last_session"] == 13 - 9
    assert a["activity_trend"] == pytest.approx((1 + 1) / (2 + 1))
    assert a["has_purchase"] == 1


def test_labels_come_only_from_the_label_window(log):
    features, labels = build_dataset(log)
    assert labels.to_dict() == {"a": 0, "b": 1}


def test_label_window_sessions_never_change_features(log):
    later = pd.concat([log, pd.DataFrame([session("b", 15, 200, deaths=50, purchase=True)])])
    pd.testing.assert_frame_equal(build_features(log), build_features(later))


def test_players_without_early_sessions_are_outside_the_cohort():
    log = pd.DataFrame([session("late", 16), session("early", 1)])
    features = build_features(log)
    assert list(features.index) == ["early"]
    assert build_labels(log, features.index).to_dict() == {"early": 1}


def test_invalid_logs_are_rejected(log):
    with pytest.raises(ValueError, match="missing columns: deaths"):
        build_features(log.drop(columns=["deaths"]))
    bad = log.copy()
    bad.loc[0, "duration_min"] = 0
    with pytest.raises(ValueError, match="duration_min"):
        build_features(bad)
