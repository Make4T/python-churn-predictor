"""Command line entry point.

    churn-predictor train   [--players N] [--seed S] [--out DIR]
    churn-predictor predict SESSIONS.csv --model DIR/churn_model.joblib [--out risks.csv]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import pandas as pd

from .features import FEATURES, build_dataset, build_features
from .generate import SimulationConfig, simulate_sessions
from .model import train_and_evaluate
from .report import write_html, write_model_card


def cmd_train(args: argparse.Namespace) -> int:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    sessions = simulate_sessions(SimulationConfig(players=args.players, seed=args.seed))
    sessions.to_csv(out / "sessions.csv", index=False)
    features, labels = build_dataset(sessions)
    run = train_and_evaluate(features, labels, seed=args.seed)

    joblib.dump({"model": run.model, "features": FEATURES, "threshold": run.report.threshold}, out / "churn_model.joblib")
    (out / "metrics.json").write_text(json.dumps(run.report.to_dict(), indent=2), encoding="utf-8")
    write_html(run, features, labels, out / "report.html", args.seed)
    write_model_card(run, out / "MODEL_CARD.md", args.seed)

    r = run.report
    selected = next(m for m in r.results if m.name == r.selected_model)
    print(f"sessions: {len(sessions):,}  players: {r.players:,}  churn rate: {r.churn_rate:.1%}")
    for m in r.results:
        print(f"  {m.name:<27} CV ROC AUC {m.cv_roc_auc_mean:.3f} +/- {m.cv_roc_auc_std:.3f}   test ROC AUC {m.test_roc_auc:.3f}")
    print(f"selected: {r.selected_model}  test ROC AUC {selected.test_roc_auc:.3f}  "
          f"precision {r.precision:.1%}  recall {r.recall:.1%}  (threshold {r.threshold:.2f})")
    print(f"report: {out / 'report.html'}")
    return 0


def cmd_predict(args: argparse.Namespace) -> int:
    features = build_features(pd.read_csv(args.sessions))  # validates the log before the model is loaded
    bundle = joblib.load(args.model)  # pickle: only load model files you created yourself
    features = features[bundle["features"]]
    risk = bundle["model"].predict_proba(features)[:, 1]
    result = pd.DataFrame({"player_id": features.index, "churn_risk": risk.round(4)})
    result["at_risk"] = result["churn_risk"] >= bundle["threshold"]
    result = result.sort_values("churn_risk", ascending=False)
    if args.out:
        result.to_csv(args.out, index=False)
        print(f"wrote {len(result)} rows to {args.out}")
    else:
        print(result.head(args.top).to_string(index=False))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="churn-predictor", description="Player churn prediction from session telemetry.")
    sub = parser.add_subparsers(dest="command", required=True)

    train = sub.add_parser("train", help="simulate telemetry, train and evaluate models, write a report")
    train.add_argument("--players", type=int, default=5000)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--out", default="reports")
    train.set_defaults(func=cmd_train)

    predict = sub.add_parser("predict", help="score players in a session CSV with a trained model")
    predict.add_argument("sessions")
    predict.add_argument("--model", required=True)
    predict.add_argument("--out")
    predict.add_argument("--top", type=int, default=10)
    predict.set_defaults(func=cmd_predict)

    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (ValueError, FileNotFoundError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
