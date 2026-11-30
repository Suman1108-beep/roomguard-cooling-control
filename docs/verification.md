# Release verification

The release was tested locally before publication. The portable commands and their scope are:

| Command | Verified outcome | Evidence |
|---|---|---|
| `python run.py verify` | File integrity, 13-case arithmetic, 104 event-day decomposition rows; 11 controller and 13 RTL-reference tests | `provenance/local_verify_verification.json` |
| `python run.py rtl` | Fresh synthetic fixture, RTL decision comparisons, packet/timeouts, selector checks and generic synthesis | `provenance/local_rtl_verification.json` |
| `python run.py controller` | Four new EnergyPlus cases, one intervention day and two recovery days; raw-output/readback checks | `provenance/local_controller_verification.json`, `local_controller_demo_results.csv` |
| Upstream archive input preparation + controller | CPU forecast reconstruction; four simulation results agree with frozen-cache run within 1e-6 on compared metrics | `provenance/upstream_input_rebuild_verification.json` |
| Original Denver FMU replay in the existing Linux container | Three fresh action branches; all complete trajectories match the archived references within declared tolerance | `provenance/local_original_boptest_verification.json` |
| Results notebook | Seven code cells executed without errors | `notebooks/Controller_Results.ipynb` |

The original replay used the existing pinned local container and already downloaded hash-verified FMUs. It did not retest a clean network download or rebuild the container image. The hosted workflows independently exercise source/evidence and RTL checks on Linux. Physical hardware and new weather-year experiments are not covered by these checks.
