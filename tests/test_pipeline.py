import json

import pandas as pd
import pytest

from churn_predictor.cli import main
from churn_predictor.features import build_dataset
from churn_predictor.generate import SESSION_COLUMNS, SimulationConfig, simulate_sessions
from churn_predictor.model import train_and_evaluate


def test_simulation_is_deterministic_and_well_formed():
    first = simulate_sessions(SimulationConfig(players=200, seed=7))
    second = simulate_sessions(SimulationConfig(players=200, seed=7))
    pd.testing.assert_frame_equal(first, second)
    assert list(first.columns) == SESSION_COLUMNS
    assert first["day"].between(0, 27).all()
    assert (first["duration_min"] > 0).all()
    assert not simulate_sessions(SimulationConfig(players=200, seed=8)).equals(first)


def test_simulation_rejects_empty_population():
    with pytest.raises(ValueError):
        simulate_sessions(SimulationConfig(players=0))


@pytest.fixture(scope="module")
def run():
    sessions = simulate_sessions(SimulationConfig(players=1500, seed=3))
    features, labels = build_dataset(sessions)
    return train_and_evaluate(features, labels, seed=3)


def test_selected_model_clearly_beats_the_baseline(run):
    by_name = {r.name: r for r in run.report.results}
    assert by_name["baseline (majority class)"].test_roc_auc == pytest.approx(0.5)
    assert by_name[run.report.selected_model].test_roc_auc > 0.75
    assert not run.report.selected_model.startswith("baseline")


def test_threshold_and_confusion_matrix_are_consistent(run):
    report = run.report
    assert 0.0 < report.threshold < 1.0
    (tn, fp), (fn, tp) = report.confusion
    assert tn + fp + fn + tp == report.test_size
    assert report.recall == pytest.approx(tp / (tp + fn))


def test_cli_trains_writes_artifacts_and_predicts(tmp_path, capsys):
    out = tmp_path / "run"
    assert main(["train", "--players", "800", "--seed", "5", "--out", str(out)]) == 0
    for name in ("report.html", "metrics.json", "MODEL_CARD.md", "churn_model.joblib", "sessions.csv"):
        assert (out / name).exists(), name
    metrics = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["players"] > 0

    risks = tmp_path / "risks.csv"
    assert main(["predict", str(out / "sessions.csv"), "--model", str(out / "churn_model.joblib"), "--out", str(risks)]) == 0
    scored = pd.read_csv(risks)
    assert len(scored) == metrics["players"]
    assert scored["churn_risk"].between(0, 1).all()
    assert scored["churn_risk"].is_monotonic_decreasing


def test_cli_reports_bad_input_without_a_traceback(tmp_path, capsys):
    bad = tmp_path / "bad.csv"
    pd.DataFrame({"player_id": ["a"], "day": [0]}).to_csv(bad, index=False)
    assert main(["predict", str(bad), "--model", "missing.joblib"]) == 2
    assert "missing columns" in capsys.readouterr().err
