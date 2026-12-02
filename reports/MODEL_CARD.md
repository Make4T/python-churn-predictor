# Model card: player churn classifier

- **Model:** logistic regression (scikit-learn pipeline), threshold 0.22
- **Task:** predict whether a player has no session in days 14-27, using only their first 14 days.
- **Data:** synthetic session telemetry (seed 42); 4687 players, churn rate 16.1%. No real player data.
- **Test results:** ROC AUC 0.826, PR AUC 0.425, precision 36.4%, recall 71.4% on 1172 held-out players.
- **Most important features:** total_minutes, active_days, avg_session_minutes.

## Intended use
Ranking players by churn risk so a live-ops team can, for example, test a re-engagement message on the riskiest group.
It is a demonstration of the workflow, not a production model.

## Limitations
- The data is simulated, so the numbers show that the pipeline works, not how well churn can be predicted for a real game.
- Players without a session in the first 14 days are outside the cohort.
- The saved model file is a pickle (joblib). Only load model files you created yourself.
