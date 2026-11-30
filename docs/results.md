# Recorded results

## Recovery experiment

See [all 13 configurations](../results/recovery/controller_comparison.csv). One five-zone simulated plant, eight event dates, 85 occupied-room episodes per configuration and 12 scored calendar days including recovery. Savings refer to HVAC electricity relative to native control, not whole-building electricity.

| Configuration | Full-period saving (%) | Event reduction (kWh) | Maximum episode exposure (K·h) | Episodes above 0.25 K·h |
|---|---:|---:|---:|---:|
| Native | 0.000 | 0.000 | 0.078 | 0 |
| Scenario, weight 2 (primary reference) | 6.484 | 15.546 | 0.146 | 0 |
| Scenario, weight 6 | 6.045 | 16.158 | 0.161 | 0 |
| Episode budget 0.25, weight 6 | 6.593 | 16.168 | 0.211 | 0 |
| Recovery + penalty, weight 6 | 6.186 | 16.997 | 0.109 | 0 |

Recovery + penalty at weight 6 has more event reduction and lower maximum exposure than scenario weight 6, but the episode-budget comparator saves more full-period electricity. No recovery variant passes the predeclared joint comparison against scenario weight 2. The only passing configuration is the existing episode-budget controller at weight 6. The error-envelope cases include breaches and frequent infeasibility and remain in the released tables.

![Recovery trade-off](../results/recovery/service_exposure_tradeoff.png)

The tables also contain event peak power, two-hour rebound peaks, illustrative TOU cost, gas, setback duration, PMV/PPD under assumed inputs, and breach counts at 0.10/0.25/0.50/1.00 K·h. Peaks are five-minute averages, not instantaneous electrical peaks.

## Earlier development and forecasting

[Development comparison](../results/development/controller_comparison.csv): 32 main cases and six additional forecast ablations. [Forecast scores](../results/forecast/forecast_comparison.csv): three source studies and four methods across five horizons. The studies and rooms are forecast evaluation domains, not additional closed-loop buildings.

[ROBOD transfer record](../results/forecast/robod_transfer_manifest.json) preserves poor cross-domain performance: the Study 07 neural model's 60-minute Brier score is about 0.284 versus 0.092 for persistence. No target-domain calibration was used. A lower Brier score is better.

## Verification boundaries

Archived verification JSON records the checks performed on the full local raw traces. `python run.py verify` checks the released evidence and unit tests; it does not claim to re-audit omitted raw traces. `python run.py controller` performs new EnergyPlus simulations and raw-output checks after the external inputs are prepared. `python run.py rtl` performs new digital tests in a synthetic engineering fixture. None is a physical board or field trial.
