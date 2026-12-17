"""Pandas aggregations and auditable scikit-learn models."""
import csv
import io
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LinearRegression

MIN_ANOMALY_SAMPLES = 20
MIN_FORECAST_MONTHS = 3


@dataclass(frozen=True)
class Forecast:
    month: pd.Period
    paise: int
    history_months: int


def records_frame(rows) -> pd.DataFrame:
    return pd.DataFrame.from_records(rows, columns=["id", "date", "description", "paise", "category"])


def anomaly_labels(paise: pd.Series) -> pd.Series:
    if len(paise) < MIN_ANOMALY_SAMPLES or paise.nunique() < 3:
        return pd.Series(False, index=paise.index, dtype=bool)
    amounts = np.log1p(paise.to_numpy(dtype=float).reshape(-1, 1))
    model = IsolationForest(n_estimators=150, contamination=0.05, random_state=42, n_jobs=1)
    return pd.Series(model.fit_predict(amounts) == -1, index=paise.index)


def month_totals(frame: pd.DataFrame) -> pd.Series:
    months = pd.to_datetime(frame["date"]).dt.to_period("M")
    return frame.groupby(months)["paise"].sum().sort_index()


def forecast(monthly: pd.Series, current_month: pd.Period) -> Forecast | None:
    complete = monthly.loc[monthly.index < current_month]
    if len(complete) < MIN_FORECAST_MONTHS:
        return None
    # A missing month could mean missing imports, so use the latest consecutive block.
    ordinals = np.array([month.ordinal for month in complete.index])
    gaps = np.flatnonzero(np.diff(ordinals) > 1)
    start = int(gaps[-1]) + 1 if len(gaps) else 0
    history = complete.iloc[start:]
    if len(history) < MIN_FORECAST_MONTHS:
        return None
    model = LinearRegression().fit(np.arange(len(history)).reshape(-1, 1), history.to_numpy(dtype=float))
    latest = history.index[-1]
    target = current_month + 1 if latest == current_month - 1 else latest + 1
    target_index = target.ordinal - history.index[0].ordinal
    next_paise = max(0, round(float(model.predict([[target_index]])[0])))
    return Forecast(target, next_paise, len(history))


def sample_csv(current_month: pd.Period) -> bytes:
    """Reproducible fictional purchases over the eight preceding months."""
    source = (
        ("Apartment rent", 7200), ("Metro ticket", 80), ("Swiggy dinner", 310),
        ("BigBasket groceries", 715), ("Home broadband", 799), ("Netflix subscription", 199),
        ("Fuel station", 640), ("Amazon household items", 840), ("Coffee with friends", 165),
        ("Electricity bill", 960), ("Pharmacy supplies", 255), ("Rapido ride", 95),
        ("Cafe lunch", 365), ("Cinema ticket", 295), ("Groceries top-up", 440),
    )
    out = io.StringIO(newline="")
    writer = csv.writer(out)
    writer.writerow(("date", "description", "amount"))
    rng = np.random.default_rng(42)
    for offset in range(8, 0, -1):
        period = current_month - offset
        for index, (description, base) in enumerate(source):
            day = 1 + index * 27 // (len(source) - 1)
            amount = round(base * float(rng.uniform(0.85, 1.15)) + (8 - offset) * 11, 2)
            writer.writerow((f"{period}-{day:02d}", description, f"{amount:.2f}"))
    writer.writerow((f"{current_month - 2}-13", "Electronics repair", "18650.00"))
    writer.writerow((f"{current_month - 1}-17", "Metro ticket adjustment", "1.00"))
    return out.getvalue().encode("utf-8")
