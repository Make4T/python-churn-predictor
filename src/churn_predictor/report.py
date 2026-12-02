"""Static HTML report and model card for a training run."""

from __future__ import annotations

import base64
import html
import io
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from .features import FEATURE_WINDOW_DAYS, LABEL_WINDOW_DAYS  # noqa: E402
from .model import TrainingRun  # noqa: E402

INK = "#d4e6ec"
MUTED = "#7f9ba6"
GRID = "#1d3a47"
SERIES = {"baseline (majority class)": "#5f7c88", "logistic regression": "#4bd7e8", "gradient boosting": "#ffb454"}


def _style(ax) -> None:
    ax.set_facecolor("#08161e")
    for spine in ax.spines.values():
        spine.set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.xaxis.label.set_color(INK)
    ax.yaxis.label.set_color(INK)
    ax.title.set_color(INK)
    ax.grid(color=GRID, linewidth=0.6)


def _png(fig) -> str:
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=130, facecolor="#08161e", bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def roc_chart(run: TrainingRun) -> str:
    fig, ax = plt.subplots(figsize=(5.4, 4.2))
    _style(ax)
    for result in run.report.results:
        fpr, tpr = run.roc_curves[result.name]
        ax.plot(fpr, tpr, color=SERIES.get(result.name, INK), linewidth=2,
                label=f"{result.name} (AUC {result.test_roc_auc:.3f})")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curve on the held-out test set")
    legend = ax.legend(loc="lower right", fontsize=8, facecolor="#0c1f29", edgecolor=GRID)
    for text in legend.get_texts():
        text.set_color(INK)
    return _png(fig)


def importance_chart(run: TrainingRun, top: int = 8) -> str:
    items = list(run.report.importance.items())[:top][::-1]
    fig, ax = plt.subplots(figsize=(5.4, 4.2))
    _style(ax)
    ax.barh([name for name, _ in items], [value for _, value in items], color="#4bd7e8")
    ax.set_xlabel("Drop in ROC AUC when the feature is shuffled")
    ax.set_title("Permutation importance")
    return _png(fig)


def segment_chart(features: pd.DataFrame, labels: pd.Series) -> str:
    buckets = pd.cut(features["active_days"], bins=[0, 2, 4, 7, 10, 14], labels=["1-2", "3-4", "5-7", "8-10", "11-14"])
    rate = labels.groupby(buckets, observed=False).mean() * 100
    fig, ax = plt.subplots(figsize=(5.4, 4.2))
    _style(ax)
    ax.bar(rate.index.astype(str), rate.values, color="#ffb454")
    ax.set_xlabel(f"Active days in the first {FEATURE_WINDOW_DAYS} days")
    ax.set_ylabel("Churn rate (%)")
    ax.set_title("Churn by early activity")
    return _png(fig)


def _table(rows: list[list[str]], header: list[str]) -> str:
    head = "".join(f"<th>{html.escape(h)}</th>" for h in header)
    body = "".join("<tr>" + "".join(f"<td>{html.escape(c)}</td>" for c in row) + "</tr>" for row in rows)
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def write_html(run: TrainingRun, features: pd.DataFrame, labels: pd.Series, path: Path, seed: int) -> None:
    r = run.report
    selected = next(m for m in r.results if m.name == r.selected_model)
    (tn, fp), (fn, tp) = r.confusion
    model_rows = [
        [m.name, f"{m.cv_roc_auc_mean:.3f} ± {m.cv_roc_auc_std:.3f}", f"{m.test_roc_auc:.3f}", f"{m.test_pr_auc:.3f}"]
        for m in r.results
    ]
    risk = (
        pd.DataFrame({"player_id": run.test_features.index, "risk": run.test_scores, "churned": run.test_labels.values})
        .sort_values("risk", ascending=False)
        .head(8)
    )
    risk_rows = [[p, f"{s:.2f}", "yes" if c else "no"] for p, s, c in risk.itertuples(index=False)]

    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Player Churn Predictor report</title>
<style>
body{{margin:0;background:#061017;color:{INK};font:15px/1.55 system-ui,Segoe UI,sans-serif}}
main{{max-width:1180px;margin:0 auto;padding:36px 28px 60px}}
h1{{margin:0 0 4px;font-size:30px}} h2{{margin:34px 0 12px;font-size:19px}}
.sub{{color:{MUTED};margin:0 0 26px}}
.kpis{{display:grid;grid-template-columns:repeat(5,1fr);gap:12px}}
.kpi{{background:#0a1b24;border:1px solid {GRID};border-radius:10px;padding:14px 16px}}
.kpi b{{display:block;font-size:26px;color:#4bd7e8}} .kpi span{{color:{MUTED};font-size:13px}}
.charts{{display:grid;grid-template-columns:repeat(3,1fr);gap:14px}}
.charts img{{width:100%;border:1px solid {GRID};border-radius:10px}}
table{{width:100%;border-collapse:collapse;background:#0a1b24;border:1px solid {GRID};border-radius:10px;overflow:hidden}}
th,td{{padding:9px 12px;text-align:left;border-bottom:1px solid {GRID}}} th{{color:{MUTED};font-weight:600}}
.two{{display:grid;grid-template-columns:1fr 1fr;gap:14px}} p.note{{color:{MUTED};font-size:13px}}
</style></head><body><main>
<h1>Player Churn Predictor</h1>
<p class="sub">Synthetic co-op survival game telemetry · features from days 0–{FEATURE_WINDOW_DAYS - 1},
churn = no session in days {FEATURE_WINDOW_DAYS}–{FEATURE_WINDOW_DAYS + LABEL_WINDOW_DAYS - 1} · seed {seed}</p>
<div class="kpis">
<div class="kpi"><b>{r.players:,}</b><span>players in cohort</span></div>
<div class="kpi"><b>{r.churn_rate:.1%}</b><span>churn rate</span></div>
<div class="kpi"><b>{selected.test_roc_auc:.3f}</b><span>test ROC AUC ({html.escape(r.selected_model)})</span></div>
<div class="kpi"><b>{r.precision:.0%}</b><span>precision at threshold {r.threshold:.2f}</span></div>
<div class="kpi"><b>{r.recall:.0%}</b><span>recall at threshold {r.threshold:.2f}</span></div>
</div>
<h2>Model comparison</h2>
{_table(model_rows, ["model", "5-fold CV ROC AUC (train)", "test ROC AUC", "test PR AUC"])}
<p class="note">The model is chosen by cross-validated ROC AUC on the training split, and the threshold by the best F1 on
out-of-fold training predictions. The test split ({r.test_size} players) is only used for these final numbers.</p>
<div class="charts">
<img alt="ROC curves" src="data:image/png;base64,{roc_chart(run)}">
<img alt="Permutation importance" src="data:image/png;base64,{importance_chart(run)}">
<img alt="Churn rate by early activity" src="data:image/png;base64,{segment_chart(features, labels)}">
</div>
<div class="two">
<div><h2>Confusion matrix (test)</h2>
{_table([["actual retained", str(tn), str(fp)], ["actual churned", str(fn), str(tp)]], ["", "predicted retained", "predicted churned"])}</div>
<div><h2>Highest-risk test players</h2>{_table(risk_rows, ["player", "churn risk", "actually churned"])}</div>
</div>
</main></body></html>"""
    path.write_text(page, encoding="utf-8")


def write_model_card(run: TrainingRun, path: Path, seed: int) -> None:
    r = run.report
    selected = next(m for m in r.results if m.name == r.selected_model)
    top = ", ".join(list(r.importance)[:3])
    path.write_text(
        f"""# Model card: player churn classifier

- **Model:** {r.selected_model} (scikit-learn pipeline), threshold {r.threshold:.2f}
- **Task:** predict whether a player has no session in days {FEATURE_WINDOW_DAYS}-{FEATURE_WINDOW_DAYS + LABEL_WINDOW_DAYS - 1}, using only their first {FEATURE_WINDOW_DAYS} days.
- **Data:** synthetic session telemetry (seed {seed}); {r.players} players, churn rate {r.churn_rate:.1%}. No real player data.
- **Test results:** ROC AUC {selected.test_roc_auc:.3f}, PR AUC {selected.test_pr_auc:.3f}, precision {r.precision:.1%}, recall {r.recall:.1%} on {r.test_size} held-out players.
- **Most important features:** {top}.

## Intended use
Ranking players by churn risk so a live-ops team can, for example, test a re-engagement message on the riskiest group.
It is a demonstration of the workflow, not a production model.

## Limitations
- The data is simulated, so the numbers show that the pipeline works, not how well churn can be predicted for a real game.
- Players without a session in the first {FEATURE_WINDOW_DAYS} days are outside the cohort.
- The saved model file is a pickle (joblib). Only load model files you created yourself.
""",
        encoding="utf-8",
    )
