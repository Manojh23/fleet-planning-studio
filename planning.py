"""Reproducible fleet demand backtesting and assumption-driven resource planning."""

import argparse
import hashlib
import html
import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def validate(frame):
    required = {"date", "market", "demand_hours"}
    if not required <= set(frame.columns):
        raise ValueError("required CSV columns: " + ",".join(sorted(required)))
    frame = frame.copy()
    frame["date"] = pd.to_datetime(frame.date, errors="raise")
    frame["demand_hours"] = pd.to_numeric(frame.demand_hours, errors="raise")
    if frame.duplicated(["date", "market"]).any():
        raise ValueError("duplicate market/date")
    if (
        frame.market.isna().any()
        or not np.isfinite(frame.demand_hours).all()
        or (frame.demand_hours < 0).any()
    ):
        raise ValueError("missing market or invalid demand")
    for market, group in frame.groupby("market"):
        dates = group.sort_values("date").date
        if len(group) < 100 or dates.diff().dropna().ne(pd.Timedelta(days=1)).any():
            raise ValueError(f"{market}: need >=100 consecutive daily observations")
    return frame.sort_values(["market", "date"])


def features(history, index, first_date):
    day = first_date + pd.Timedelta(days=index)
    return [
        index,
        math.sin(day.dayofweek * 2 * math.pi / 7),
        math.cos(day.dayofweek * 2 * math.pi / 7),
        history[index - 7],
        history[index - 14],
        float(np.mean(history[index - 7 : index])),
    ]


def forecast(values, first_date, horizon, model):
    history = list(map(float, values))
    count = len(history)
    fitted = None
    if model == "ridge":
        x = [features(history, i, first_date) for i in range(28, count)]
        fitted = make_pipeline(StandardScaler(), Ridge(alpha=10)).fit(x, history[28:])
    elif model != "seasonal_naive":
        raise ValueError("unknown model")
    for i in range(count, count + horizon):
        prediction = (
            history[i - 7]
            if fitted is None
            else fitted.predict([features(history, i, first_date)])[0]
        )
        history.append(max(0, float(prediction)))
    return np.array(history[count:])


def scores(actual, prediction):
    actual = np.array(actual)
    prediction = np.array(prediction)
    absolute = np.abs(actual - prediction)
    return dict(
        mae=float(absolute.mean()),
        wape=float(absolute.sum() / np.abs(actual).sum())
        if np.abs(actual).sum()
        else None,
        bias=float(np.mean(prediction - actual)),
    )


def backtest(group, horizon=7):
    group = group.sort_values("date")
    values = group.demand_hours.to_numpy()
    start = group.date.iloc[0]
    origins = list(range(max(70, len(values) - 56), len(values) - horizon + 1, horizon))
    results = []
    for origin in origins:
        for model in ("seasonal_naive", "ridge"):
            # Calibration uses ONLY observations strictly before this forecast origin.
            calibration = forecast(values[: origin - 14], start, 14, model)
            radius = float(
                np.quantile(np.abs(values[origin - 14 : origin] - calibration), 0.9)
            )
            predictions = forecast(values[:origin], start, horizon, model)
            for step, prediction in enumerate(predictions):
                actual = float(values[origin + step])
                low = max(0, float(prediction - radius))
                high = float(prediction + radius)
                results.append(
                    dict(
                        market=group.market.iloc[0],
                        model=model,
                        origin=str(group.date.iloc[origin].date()),
                        date=str(group.date.iloc[origin + step].date()),
                        horizon=step + 1,
                        actual=actual,
                        predicted=float(prediction),
                        low=low,
                        high=high,
                        covered=low <= actual <= high,
                    )
                )
    return results


def resource_plan(demand, assumptions):
    a = assumptions
    if demand < 0 or not math.isfinite(demand):
        raise ValueError("invalid demand")
    bounds = {
        "availability": (0, 1),
        "productive_fraction": (0, 1),
        "charger_utilization": (0, 1),
        "charging_efficiency": (0, 1),
        "fleet_size": (1, 100000),
        "charge_hours_per_vehicle": (0, 23),
        "shift_hours": (1, 24),
        "charging_window_hours": (1, 24),
        "charger_kw": (1, 10000),
        "turnaround_hours": (0, 23),
        "growth": (-0.99, 10),
        "kwh_per_service_hour": (0, 1000),
        "trips_per_service_hour": (0, 100),
        "support_minutes_per_trip": (0, 1000),
        "maintenance_minutes_per_vehicle": (0, 1000),
        "staff_hourly_cost": (0, 10000),
        "energy_cost_per_kwh": (0, 100),
        "fleet_cost_per_vehicle_day": (0, 10000),
    }
    for key, (low, high) in bounds.items():
        if key not in a or not math.isfinite(a[key]) or not low <= a[key] <= high:
            raise ValueError("invalid assumption " + key)
    for key in ("productive_fraction", "charging_efficiency", "charger_utilization"):
        if a[key] == 0:
            raise ValueError(key + " must be positive")
    service_hours = demand * (1 + a["growth"])
    supply = (
        a["fleet_size"]
        * a["availability"]
        * max(0, 24 - a["charge_hours_per_vehicle"] - a["turnaround_hours"])
    )
    energy = service_hours * a["kwh_per_service_hour"] / a["charging_efficiency"]
    charger_hours = energy / a["charger_kw"]
    chargers = math.ceil(
        charger_hours / (a["charging_window_hours"] * a["charger_utilization"])
    )
    workload = (
        service_hours * a["trips_per_service_hour"] * a["support_minutes_per_trip"] / 60
        + a["fleet_size"] * a["maintenance_minutes_per_vehicle"] / 60
    )
    staff = math.ceil(workload / (a["shift_hours"] * a["productive_fraction"]))
    return dict(
        demand_hours=service_hours,
        supply_hours=supply,
        unserved_hours=max(0, service_hours - supply),
        operations_workload_hours=workload,
        staff_per_day=staff,
        charging_kwh=energy,
        charger_bays=chargers,
        daily_cost=staff * a["shift_hours"] * a["staff_hourly_cost"]
        + energy * a["energy_cost_per_kwh"]
        + a["fleet_size"] * a["fleet_cost_per_vehicle_day"],
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="fixtures/fleet_daily.csv")
    ap.add_argument("--scenarios", default="fixtures/scenarios.json")
    ap.add_argument("--output", default="reports/demo")
    args = ap.parse_args()
    frame = validate(pd.read_csv(args.data))
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    summary = {}
    plans = []
    forecasts = []
    config = json.loads(Path(args.scenarios).read_text())
    for market, group in frame.groupby("market"):
        records = backtest(group)
        rows.extend(records)
        metrics = {}
        for model in ("seasonal_naive", "ridge"):
            subset = [r for r in records if r["model"] == model]
            metrics[model] = {
                **scores(
                    [r["actual"] for r in subset], [r["predicted"] for r in subset]
                ),
                "interval_coverage": float(np.mean([r["covered"] for r in subset])),
                "test_days": len(subset),
            }
        selected = min(metrics, key=lambda m: metrics[m]["mae"])
        values = group.demand_hours.to_numpy()
        start = group.date.iloc[0]
        point = forecast(values, start, 7, selected)
        calibration = forecast(values[:-14], start, 14, selected)
        radius = float(np.quantile(np.abs(values[-14:] - calibration), 0.9))
        summary[market] = dict(
            selected_model=selected,
            selection="lowest historical rolling-origin MAE",
            backtest=metrics,
        )
        for step, p in enumerate(point):
            date = str((group.date.iloc[-1] + pd.Timedelta(days=step + 1)).date())
            forecasts.append(
                dict(
                    market=market,
                    date=date,
                    model=selected,
                    predicted=float(p),
                    low=max(0, float(p - radius)),
                    high=float(p + radius),
                )
            )
            for scenario, overrides in config["scenarios"].items():
                assumptions = {**config["base"], **overrides}
                for level, demand in [
                    ("low", max(0, float(p - radius))),
                    ("point", float(p)),
                    ("high", float(p + radius)),
                ]:
                    plans.append(
                        dict(
                            market=market,
                            date=date,
                            scenario=scenario,
                            level=level,
                            **resource_plan(demand, assumptions),
                        )
                    )
    report = dict(
        data_type="synthetic daily demand; no Zoox operational data",
        data_sha256=hashlib.sha256(Path(args.data).read_bytes()).hexdigest(),
        assumptions=config,
        markets=summary,
        uncertainty="Symmetric 90th-percentile absolute residual bands from a preceding 14-day recursive calibration window; empirical, not guaranteed coverage.",
        limitations="Model selection reuses historical backtests; selected-model metrics are not an independent final holdout. Resource scenarios are arithmetic assumptions, not dispatch optimization.",
    )
    pd.DataFrame(rows).to_csv(out / "forecast_vs_actual.csv", index=False)
    pd.DataFrame(forecasts).to_csv(out / "next_week.csv", index=False)
    pd.DataFrame(plans).to_csv(out / "resource_scenarios.csv", index=False)
    (out / "report.json").write_text(json.dumps(report, indent=2))
    # Portable decision-support report: explicit assumptions + future resource consequences.
    body = "<h1>Fleet Planning Studio</h1><p>Synthetic planning sandbox: forecasts, uncertainty, and resource constraints.</p>"
    body += (
        "<h2>Model comparison</h2><pre>"
        + html.escape(json.dumps(summary, indent=2))
        + "</pre>"
    )
    body += "<h2>Next-week forecast</h2>" + pd.DataFrame(forecasts).round(2).to_html(
        index=False
    )
    body += "<h2>Scenario planning — point forecast</h2>" + pd.DataFrame(
        [r for r in plans if r["level"] == "point"]
    ).round(2).to_html(index=False)
    body += (
        "<h2>Assumptions and limitations</h2><pre>"
        + html.escape(json.dumps(report, indent=2))
        + "</pre>"
    )
    (out / "report.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>Fleet Planning Studio</title><style>body{font:15px system-ui;margin:36px;max-width:1400px}table{border-collapse:collapse;font-size:13px}td,th{padding:8px;border:1px solid #cad6de}pre{white-space:pre-wrap;background:#eef3f6;padding:20px}</style>'
        + body
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
