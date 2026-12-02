"""Train, compare and evaluate churn models."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler


def candidate_models(seed: int) -> dict[str, Pipeline]:
    return {
        "baseline (majority class)": make_pipeline(DummyClassifier(strategy="prior")),
        "logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "gradient boosting": make_pipeline(
            HistGradientBoostingClassifier(max_iter=250, learning_rate=0.05, max_leaf_nodes=15, random_state=seed)
        ),
    }


@dataclass
class ModelResult:
    name: str
    cv_roc_auc_mean: float
    cv_roc_auc_std: float
    test_roc_auc: float
    test_pr_auc: float


@dataclass
class TrainingReport:
    players: int
    churn_rate: float
    test_size: int
    selected_model: str
    threshold: float
    precision: float
    recall: float
    confusion: list[list[int]]
    results: list[ModelResult] = field(default_factory=list)
    importance: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class TrainingRun:
    model: Pipeline
    report: TrainingReport
    roc_curves: dict[str, tuple[np.ndarray, np.ndarray]]
    test_features: pd.DataFrame
    test_labels: pd.Series
    test_scores: np.ndarray


def pick_threshold(labels: pd.Series, scores: np.ndarray) -> float:
    """Threshold with the best F1 score. Churn is the minority class, so 0.5 would miss most churners."""
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    f1 = 2 * precision[:-1] * recall[:-1] / np.clip(precision[:-1] + recall[:-1], 1e-12, None)
    return float(thresholds[int(np.argmax(f1))])


def train_and_evaluate(
    features: pd.DataFrame, labels: pd.Series, seed: int = 42, threshold: float | None = None
) -> TrainingRun:
    """Cross-validate every candidate on the training split, pick the best real model by CV ROC AUC
    and report its held-out test metrics. Model and threshold are chosen from training data only;
    the test split is used once, for the final numbers."""
    if labels.nunique() < 2:
        raise ValueError("labels contain only one class; generate more players")
    x_train, x_test, y_train, y_test = train_test_split(
        features, labels, test_size=0.25, stratify=labels, random_state=seed
    )
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)

    results: list[ModelResult] = []
    fitted: dict[str, Pipeline] = {}
    roc_curves: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for name, pipeline in candidate_models(seed).items():
        cv = cross_val_score(pipeline, x_train, y_train, cv=folds, scoring="roc_auc")
        pipeline.fit(x_train, y_train)
        scores = pipeline.predict_proba(x_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, scores)
        roc_curves[name] = (fpr, tpr)
        fitted[name] = pipeline
        results.append(
            ModelResult(
                name=name,
                cv_roc_auc_mean=float(cv.mean()),
                cv_roc_auc_std=float(cv.std()),
                test_roc_auc=float(roc_auc_score(y_test, scores)),
                test_pr_auc=float(average_precision_score(y_test, scores)),
            )
        )

    real_models = [r for r in results if not r.name.startswith("baseline")]
    best = max(real_models, key=lambda r: r.cv_roc_auc_mean)
    model = fitted[best.name]
    if threshold is None:
        out_of_fold = cross_val_predict(
            candidate_models(seed)[best.name], x_train, y_train, cv=folds, method="predict_proba"
        )[:, 1]
        threshold = pick_threshold(y_train, out_of_fold)
    scores = model.predict_proba(x_test)[:, 1]
    predicted = (scores >= threshold).astype(int)

    importance = permutation_importance(
        model, x_test, y_test, scoring="roc_auc", n_repeats=8, random_state=seed
    )
    ranked = sorted(
        zip(features.columns, importance.importances_mean), key=lambda item: item[1], reverse=True
    )

    report = TrainingReport(
        players=int(len(labels)),
        churn_rate=float(labels.mean()),
        test_size=int(len(y_test)),
        selected_model=best.name,
        threshold=threshold,
        precision=float(precision_score(y_test, predicted, zero_division=0)),
        recall=float(recall_score(y_test, predicted, zero_division=0)),
        confusion=confusion_matrix(y_test, predicted, labels=[0, 1]).tolist(),
        results=results,
        importance={name: float(value) for name, value in ranked},
    )
    return TrainingRun(model, report, roc_curves, x_test, y_test, scores)
