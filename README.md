# Player Churn Predictor

A small, complete machine-learning project: it predicts which players of a co-op survival game will stop playing,
using only what they did in their first two weeks. It covers the whole workflow, from raw session telemetry to
features, model comparison, threshold choice, evaluation, a report and a model card, with tests and CI.

![Churn report](docs/report.png)

## Results (seed 42, 5 000 simulated players)

| model | 5-fold CV ROC AUC (train) | test ROC AUC | test PR AUC |
| --- | --- | --- | --- |
| baseline (majority class) | 0.500 | 0.500 | 0.161 |
| **logistic regression** (selected) | **0.831 ± 0.013** | **0.826** | **0.425** |
| gradient boosting | 0.803 ± 0.013 | 0.813 | 0.408 |

4 687 players had a session in their first 14 days; 16.1 % of them churned. At the chosen threshold (0.22) the model
finds **71 % of churners** (recall) and **36 %** of the players it flags really churn (precision). Ranked by risk, that
is enough to point a re-engagement campaign at the right group.

Two findings worth noting:

- **The simple model won.** Logistic regression beat gradient boosting in cross-validation, so it was selected. The
  churn signal here is mostly about the amount of early play, which a linear model captures well.
- **Early activity dominates.** Total minutes played and active days carry most of the predictive power
  (permutation importance). Players active on only 1–2 of their first 14 days churn at almost 40 %.

## How it works

```text
simulate_sessions()      session log: player, day, duration, deaths, low-oxygen events, items, co-op, purchase
        │
build_features()         days 0-13 only → 11 features per player (sessions, active days, deaths/hour, trend …)
build_labels()           days 14-27 only → churned = no session in that window
        │
train_and_evaluate()     stratified 75/25 split → 5-fold CV of 3 candidates on the training split
                         → best model by CV ROC AUC → threshold by best F1 on out-of-fold predictions
                         → final metrics once on the test split → permutation importance
        │
report.html · metrics.json · MODEL_CARD.md · churn_model.joblib
```

Design choices that keep the evaluation honest:

- **No label leakage.** Features and labels come from separate time windows, and a test proves that adding
  sessions to the label window never changes a feature. A mutation check (removing the window filter) fails 3 tests.
- **The test split is touched once.** Model selection and the decision threshold use training data only.
- **A baseline is always reported**, so the model's numbers have something to be compared with.
- **The threshold is chosen, not assumed.** Churners are the minority class, so 0.5 would miss most of them.

### About the data

The telemetry is **simulated** (`generate.py`), because real player data is not public. Churn is not drawn as a
hidden label: each simulated player decides day by day whether to play, based on engagement, frustration from
deaths and playing with friends, and churn is then observed from the session log, as it would be with real data.
The numbers show that the pipeline works; they are not a claim about any real game. The project continues the
[SQL Game Telemetry Lab](https://github.com/Make4T/sql-game-telemetry-lab) and the
[Python Telemetry Analyzer](https://github.com/Make4T/python-telemetry-analyzer): from querying and summarising
telemetry to predicting from it.

## Run it

Python 3.10+:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"

churn-predictor train --players 5000 --seed 42 --out reports
churn-predictor predict reports/sessions.csv --model reports/churn_model.joblib --out risks.csv
python -m pytest -q
```

`train` writes `reports/report.html`, `metrics.json`, `MODEL_CARD.md`, the session log and the model.
`predict` scores any session CSV with the same columns and lists players by churn risk. The model file is a joblib
pickle: only load model files you created yourself.

## Tests and CI

11 pytest tests cover feature values on a hand-made log, the label window, leakage, input validation, determinism of
the simulation, that the selected model clearly beats the baseline, consistency of the confusion matrix and an
end-to-end CLI run. GitHub Actions runs them on Python 3.10 and 3.12, trains on a small population and uploads the
HTML report as a build artifact.

## Repository map

| Path | Purpose |
| --- | --- |
| `src/churn_predictor/generate.py` | Seeded session telemetry simulation |
| `src/churn_predictor/features.py` | Validation, feature window and labels |
| `src/churn_predictor/model.py` | Model comparison, threshold, evaluation, importance |
| `src/churn_predictor/report.py` | HTML report with charts and the model card |
| `src/churn_predictor/cli.py` | `train` and `predict` commands |
| `tests/` | pytest suite |
| `reports/` | Report, metrics and model card from the seed-42 run |

## License

MIT
