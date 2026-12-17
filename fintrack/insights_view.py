"""Model performance, forecasting, and expense review."""
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from .categorization import COOLDOWN, DRIFT_THRESHOLD, MIN_LABELS, MIN_NEW, STARTER_VERSION, WINDOW, monitor, retrain, starter_model
from .planning import forecast_report
from .transactions import ValidationError, today
from .ui import chart, header, money, notice


def _forecast(frame):
    st.subheader("Monthly spending forecast")
    current = pd.Period(today(), freq="M")
    monthly, prediction, comparison, metrics = forecast_report(frame, current)
    if not prediction:
        st.info("Linear Regression needs at least three consecutive completed months with expenses.")
        return
    stale = prediction.month < current
    label = "Historical estimate" if stale else "Forecast"
    st.metric(f"{label} · {prediction.month.strftime('%B %Y')}", money(prediction.paise), border=True)
    history = monthly.loc[monthly.index < current].tail(prediction.history_months)
    st.caption(f"Linear Regression uses {prediction.history_months} consecutive completed months. "
               f"The last completed month baseline is {money(int(history.iloc[-1]))}."
               + (" Add more recent expenses for a forward-looking forecast." if stale else
                  " When the ledger is current, the target is next month, so the model predicts two months beyond its latest input."))
    figure = go.Figure()
    recorded = monthly.tail(24)
    grid = pd.period_range(recorded.index[0], recorded.index[-1], freq="M")
    figure.add_scatter(x=grid.to_timestamp(), y=recorded.reindex(grid) / 100, name="Recorded spending",
                       mode="lines+markers", line=dict(color="#a72a3b", width=3), hovertemplate="₹%{y:,.2f}")
    figure.add_scatter(x=[prediction.month.start_time], y=[prediction.paise / 100], name=label,
                       mode="markers", marker=dict(color="#d58226", symbol="diamond", size=13),
                       hovertemplate="₹%{y:,.2f}")
    chart(figure)
    st.subheader("Rolling-origin backtest")
    if not metrics:
        st.info("Forecast error needs three or more completed holdout months at the forecast horizon.")
        return
    st.caption(f"Each of {len(comparison)} holdout months is predicted using only earlier completed months at the same lead.")
    st.dataframe(pd.DataFrame([(name, money(round(mae)), money(round(rmse))) for name, (mae, rmse) in metrics.items()],
                              columns=["Model", "MAE", "RMSE"]), hide_index=True)
    figure = go.Figure()
    for name, color in zip(comparison.columns[1:], ("#a72a3b", "#da7a18", "#8c6365")):
        figure.add_scatter(x=comparison["Month"], y=comparison[name] / 100, name=name, mode="lines+markers",
                           line=dict(color=color, width=2), hovertemplate="₹%{y:,.2f}")
    chart(figure)


def _anomalies(frame):
    st.subheader("Unusual expenses")
    st.caption("Isolation Forest compares amounts and their ratio to the category median. "
               "It needs 20 expenses with at least three distinct amounts. A flag is a prompt to review an expense.")
    expenses = frame.loc[frame["kind"] == "Expense"]
    if expenses["anomaly_score"].notna().sum() == 0:
        st.info("There are too few eligible expenses to calculate anomaly scores.")
        return
    flagged = expenses.loc[expenses["anomaly"]].nlargest(50, "anomaly_score")
    if flagged.empty:
        st.info("No review flags for this ledger.")
        return
    medians = expenses.groupby("category")["paise"].median()
    rows = [(item.date, item.description, item.category, money(item.paise), money(round(medians[item.category])),
             round(item.anomaly_score, 3)) for item in flagged.itertuples()]
    st.dataframe(pd.DataFrame(rows, columns=["Date", "Description", "Category", "Amount", "Category median", "Score"]),
                 hide_index=True)
    st.caption("Higher scores indicate more unusual amounts. Up to 50 flags are shown.")


def _metrics(result, label):
    st.markdown(f"**{label}**")
    for column, (key, title) in zip(st.columns(4), (("accuracy", "Accuracy"), ("precision", "Precision"),
                                                   ("recall", "Recall"), ("f1", "F1 score"))):
        column.metric(title, f"{result[key]:.0%}", border=True)
    st.caption(f"{result['count']} holdout descriptions. Precision, recall, and F1 use macro averages.")
    matrix = np.asarray(result["matrix"])
    labels = result["labels"]
    figure = go.Figure(go.Heatmap(z=matrix, x=labels, y=labels, text=matrix, texttemplate="%{text}",
                                  colorscale=[[0, "#fff0e4"], [.5, "#efa363"], [1, "#d76c62"]], showscale=False,
                                  textfont=dict(color="#220c0f"), hovertemplate="Actual %{y}<br>Predicted %{x}<br>%{z}<extra></extra>"))
    figure.update_xaxes(title_text="Predicted category")
    figure.update_yaxes(title_text="Actual category", autorange="reversed", automargin=True)
    chart(figure, currency_axis=None)


def _categorization(db, user_id, classifier, demo):
    st.subheader("Categorization performance")
    st.caption("TF-IDF and Logistic Regression with keyword fallback. Model confidence is an uncalibrated score.")
    st.metric("Active account version", classifier.version, border=True)
    history = db.model_history(user_id)
    version_options = [STARTER_VERSION, *(row["version"] for row in history)]
    selected = st.selectbox("Monitoring version", version_options,
                            index=version_options.index(classifier.version) if classifier.version in version_options else 0)
    monitor_result = monitor(db.prediction_log(user_id, selected))
    count, coverage = monitor_result["count"], monitor_result["coverage"]
    confidence = monitor_result["confidence"]
    agreement = monitor_result["agreement"]
    fields = (("Saved predictions", str(count)), ("ML coverage", "—" if coverage is None else f"{coverage:.0%}"),
              ("Mean ML confidence", "—" if confidence is None else f"{confidence:.0%}"),
              ("Reviewed agreement", "—" if agreement is None else f"{agreement:.0%}"))
    for column, (label, value) in zip(st.columns(4), fields):
        column.metric(label, value, border=True)
    st.caption(f"Most recent {count} saved expense predictions for this version. "
               f"Agreement uses {monitor_result['reviewed']} explicitly reviewed predictions.")
    shift = monitor_result["shift"]
    if shift is None:
        st.info(f"Potential drift needs {WINDOW * 2} saved predictions for the same version.")
    else:
        detail = f"Prediction mix changed by {shift:.0%} between the two most recent groups of {WINDOW}."
        if shift >= DRIFT_THRESHOLD:
            st.warning(detail + " Review whether your merchant mix or categorization behavior changed.")
        else:
            st.caption(detail)
        st.caption("This monitors changes in predicted categories and fallback routing. Accuracy requires reviewed labels.")
    st.subheader("Account feedback and retraining")
    st.caption(f"Mark a category as reviewed in Transactions. A run needs at least {MIN_LABELS} eligible distinct "
               "descriptions, two categories with at least five training examples each, and a usable holdout.")
    st.caption(f"Repeat runs need {MIN_NEW} new or changed eligible labels and a {COOLDOWN // 3600}-hour cooldown. "
               "Only the account’s reviewed expenses enter training. The same normalized description always stays "
               "in the same train or holdout partition. Promotion requires macro F1 ≥ 40%, at least the keyword "
               "baseline F1, and accuracy within 10 percentage points of the baseline.")
    if st.button("Train with reviewed categories", icon=":material/model_training:", type="primary"):
        try:
            with st.spinner("Fitting and evaluating a bounded candidate…"):
                promoted = retrain(db, user_id)
        except ValidationError as error:
            st.warning(str(error))
        else:
            notice("New personal model activated." if promoted else "Candidate evaluated. The active model was kept.")
    if history:
        st.dataframe(pd.DataFrame([
            (row["version"], datetime.fromtimestamp(row["trained_at"], timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
             "Active" if row["active"] else "Superseded" if json.loads(row["report"])["promoted"] else "Below promotion threshold")
            for row in history
        ], columns=["Version", "Run time", "Status"]), hide_index=True)
    if selected == STARTER_VERSION:
        st.caption("Starter data consists of 56 handwritten fictional training descriptions and 14 fictional holdout descriptions. "
                   "These results describe the synthetic holdout.")
        _metrics(starter_model()[1], "Starter synthetic evaluation")
    else:
        report = next(json.loads(row["report"]) for row in history if row["version"] == selected)
        source = "fictional guest labels" if demo else "account-reviewed labels"
        st.caption(f"Fitted on {report['training_rows']} {source}. Small or repeatedly used holdouts can give unstable estimates.")
        _metrics(report["candidate"], "Personal model evaluation")
        st.caption(f"Keyword baseline macro F1 {report['rules']['f1']:.0%} · accuracy {report['rules']['accuracy']:.0%}.")


def insights(db, user_id, frame, *, classifier, demo, **_):
    header("AI insights", "Review spending forecasts, unusual expenses, and categorization performance.")
    section = st.segmented_control("Insight view", ("Forecast", "Unusual expenses", "Categorization"),
                                   default="Forecast", label_visibility="collapsed")
    if section == "Unusual expenses":
        _anomalies(frame)
    elif section == "Categorization":
        _categorization(db, user_id, classifier, demo)
    else:
        _forecast(frame)

