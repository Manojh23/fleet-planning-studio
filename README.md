# Fleet Planning Studio

A forecasting and scenario-planning application for the resources behind a growing vehicle service. It converts daily demand CSVs into reproducible backtests, a seven-day forecast, and staffing/charging/capacity/cost scenarios. **All included observations and market names are synthetic; this is not a Zoox deployment or fleet model.**

## What it does

- Validates date continuity, duplicate market/date keys, numeric demand, and minimum history before fitting.
- Compares weekly seasonal-naive and standardized Ridge models with expanding-window, seven-day rolling-origin backtests. Lagged demand, historical rolling means, trend, and weekday features never use future actuals; multi-step prediction is recursive.
- Reports MAE, WAPE, signed bias, interval coverage, and forecast-versus-actual CSVs per market/model. Model selection is based on historical MAE, so those same backtests are not an independent final evaluation of the selected model.
- Calibrates an empirical error band from a strictly earlier 14-day recursive forecast. Reports observed coverage rather than claiming guaranteed uncertainty calibration.
- Translates demand and its low/point/high estimates into available supply hours, unmet demand, support/maintenance workload, staff shifts, charging energy, charger bays, and daily cost.
- Compares market growth, maintenance pressure, and faster-charging assumptions. Explicit equations and exported assumptions make it possible to challenge a result before acting on it.

## Run

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
python generate_fixture.py
python -m unittest discover -s tests -v
python planning.py
# open reports/demo/report.html
```

The HTML report is self-contained; CSV and JSON outputs support spreadsheet review or another dashboard. The checked-in fixture is reproducible with seed 2718. CI config reruns the focused checks and generates report artifacts.

## Planning equations and limitations

`available supply = fleet × availability × (24 − charging hours − turnaround hours)`

`charging kWh = forecast service hours × kWh per service hour / efficiency`

`charger bays = ceil(charging kWh / charger kW / window hours / target utilization)`

Staffing uses support minutes per estimated trip plus maintenance minutes per vehicle, divided by productive shift hours. Costs combine staff time, charging energy, and a per-vehicle daily cost. These are transparent planning approximations, **not** charger scheduling, causal explanations, queueing guarantees, or dispatch optimization. No real utilization, charging curves, vehicle constraints, labor rules, or weather data is represented. Review assumptions with domain owners and reserve a final time holdout before making operational decisions. A simple baseline can win; there is no LLM inventing forecast numbers.
