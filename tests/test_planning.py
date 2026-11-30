import json
from pathlib import Path
import unittest
import numpy as np
import pandas as pd
from planning import forecast, resource_plan, validate


class PlanningTests(unittest.TestCase):
    def test_recursive_forecast_never_reads_future(self):
        values = np.arange(100, dtype=float) + 100
        original = forecast(values[:80], pd.Timestamp("2026-01-01"), 7, "ridge")
        values[80:] = 999999
        np.testing.assert_allclose(
            original, forecast(values[:80], pd.Timestamp("2026-01-01"), 7, "ridge")
        )

    def test_scenario_response(self):
        config = json.loads(Path("fixtures/scenarios.json").read_text())
        base = resource_plan(1000, config["base"])
        growth = resource_plan(1000, {**config["base"], "growth": 0.5})
        self.assertGreater(growth["staff_per_day"], base["staff_per_day"])
        self.assertGreater(growth["unserved_hours"], base["unserved_hours"])
        self.assertGreater(growth["charging_kwh"], base["charging_kwh"])

    def test_duplicate_rejected(self):
        f = pd.read_csv("fixtures/fleet_daily.csv")
        with self.assertRaises(ValueError):
            validate(pd.concat([f, f.iloc[:1]]))


if __name__ == "__main__":
    unittest.main()
