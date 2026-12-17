"""Ledger analytics and paise-based what-if projections."""
from dataclasses import dataclass
from statistics import median

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LinearRegression

from .analytics import MIN_ANOMALY_SAMPLES, MIN_FORECAST_MONTHS, forecast, month_totals
from .transactions import today

LEDGER_COLUMNS = ("id", "date", "description", "paise", "category", "kind", "reviewed",
                  "predicted_category", "prediction_source", "confidence", "model_version")


def ledger_frame(rows):
    frame = pd.DataFrame.from_records(rows, columns=LEDGER_COLUMNS)
    frame["month"] = pd.to_datetime(frame["date"]).dt.to_period("M")
    frame["anomaly"] = False
    frame["anomaly_score"] = np.nan
    expenses = frame.loc[frame["kind"] == "Expense"]
    if len(expenses) >= MIN_ANOMALY_SAMPLES and expenses["paise"].nunique() >= 3:
        amounts = expenses["paise"].to_numpy(dtype=float)
        category_median = expenses.groupby("category")["paise"].transform("median").to_numpy(dtype=float)
        features = np.column_stack((np.log1p(amounts), np.log(amounts / category_median)))
        model = IsolationForest(n_estimators=80, max_samples=256, contamination=0.05, random_state=42, n_jobs=1)
        model.fit(features)
        scores = model.decision_function(features)
        frame.loc[expenses.index, "anomaly_score"] = -scores
        frame.loc[expenses.index, "anomaly"] = scores < 0
    return frame


def totals(frame):
    income = int(frame.loc[frame["kind"] == "Income", "paise"].sum())
    spending = int(frame.loc[frame["kind"] == "Expense", "paise"].sum())
    return income, spending, income - spending


def budget_rows(frame, month, budgets):
    expenses = frame.loc[frame["kind"] == "Expense"]
    current = expenses.loc[expenses["month"] == month].groupby("category")["paise"].sum()
    previous = expenses.loc[expenses["month"] == month - 1].groupby("category")["paise"].sum()
    return [(category, budget, int(current.get(category, 0)), int(previous.get(category, 0)))
            for category, budget in sorted(budgets.items())]


def recurring_expenses(frame):
    complete = pd.Period(today(), freq="M")
    rows = frame.loc[(frame["kind"] == "Expense") & frame["month"].between(complete - 6, complete - 1)]
    recurring = []
    if rows.empty:
        return recurring
    for _, group in rows.groupby(rows["description"].str.casefold()):
        latest = group.sort_values("date", ascending=False).iloc[0]
        months = sorted(set(group["month"]))
        if len(months) < 3 or months[-1] < complete - 2:
            continue
        amounts = group["paise"].tolist()
        midpoint = median(amounts)
        adjacent = sum(right.ordinal - left.ordinal == 1 for left, right in zip(months, months[1:]))
        monthly = group.groupby("month").size()
        if adjacent >= 2 and monthly.median() == 1 and all(abs(amount - midpoint) <= midpoint * .20 for amount in amounts):
            recurring.append((latest["description"], round(midpoint), len(months)))
    return sorted(recurring, key=lambda row: (-row[1], row[0]))


def forecast_report(frame, current):
    monthly = month_totals(frame.loc[frame["kind"] == "Expense"])
    prediction = forecast(monthly, current)
    columns = ["Month", "Actual", "Linear regression", "Last completed month"]
    if not prediction:
        return monthly, None, pd.DataFrame(columns=columns), {}
    history = monthly.loc[monthly.index < current].tail(prediction.history_months)
    lead = prediction.month.ordinal - history.index[-1].ordinal
    rows = []
    for length in range(MIN_FORECAST_MONTHS, len(history) - lead + 1):
        train = history.iloc[:length]
        candidate = LinearRegression().fit(np.arange(length).reshape(-1, 1), train.to_numpy(dtype=float))
        index = length + lead - 1
        estimate = max(0, round(float(candidate.predict([[index]])[0])))
        rows.append((history.index[index].start_time, int(history.iloc[index]), estimate, int(train.iloc[-1])))
    comparison = pd.DataFrame(rows, columns=columns)
    metrics = {}
    if len(comparison) >= 3:
        for model in columns[2:]:
            errors = (comparison[model] - comparison["Actual"]).to_numpy(dtype=float)
            metrics[model] = (float(np.abs(errors).mean()), float(np.sqrt(np.square(errors).mean())))
    return monthly, prediction, comparison, metrics


def _rounded_division(number, denominator):
    return (number + denominator // 2) // denominator


@dataclass(frozen=True)
class Scenario:
    income: int
    expenses: int
    savings: int
    baseline_savings: int
    balance: int
    baseline_balance: int


def scenario_baseline(frame, current, months):
    """Use recorded completed months containing any transaction."""
    recent = frame.loc[frame["month"].between(current - months, current - 1)]
    count = recent["month"].nunique()
    if count == 0:
        return 0, 0, {}
    income, _, _ = totals(recent)
    categories = recent.loc[recent["kind"] == "Expense"].groupby("category")["paise"].sum()
    return count, _rounded_division(income, count), {
        category: _rounded_division(int(paise), count) for category, paise in categories.items()
    }


def simulate(income, categories, starting_balance, months, income_change, cuts, extra_expenses):
    adjusted_income = _rounded_division(income * (100 + income_change), 100)
    adjusted_expenses = sum(_rounded_division(amount * (100 - cuts.get(category, 0)), 100)
                            for category, amount in categories.items()) + extra_expenses
    baseline_savings = income - sum(categories.values())
    savings = adjusted_income - adjusted_expenses
    return Scenario(adjusted_income, adjusted_expenses, savings, baseline_savings,
                    starting_balance + savings * months, starting_balance + baseline_savings * months)

